"""Torch image resampling/alpha blending on one GPU; matching/flow stay on CPU."""
import cv2
import os
import numpy as np

from .video_spiral_blend import FrameBlender,corners


class TensorFrameBlender(FrameBlender):
    def __init__(self,image_hws,feather=.08,device='cuda:0',border_trim=0.):
        super().__init__(image_hws,feather,border_trim)
        import torch
        self.torch = torch
        self.device = torch.device(device)
        if self.device.type == 'cuda':
            index = 0 if self.device.index is None else self.device.index
            if not torch.cuda.is_available() or index >= torch.cuda.device_count():
                raise RuntimeError('GPU blending unavailable; launch with CUDA_VISIBLE_DEVICES=6 or set blend_device="cpu"')
            torch.cuda.set_device(index)
            torch.empty(1,device=self.device)
            print(f'[Spiral blend GPU] logical={self.device}; CUDA_VISIBLE_DEVICES={os.environ.get("CUDA_VISIBLE_DEVICES","<unset>")}; {torch.cuda.get_device_name(index)}',flush=True)
        elif self.device.type != 'cpu':
            raise ValueError('Blend device must be cuda or cpu')
        # CPU is supported explicitly for numerical tests; production CPU uses OpenCV.
        self.masks = [torch.as_tensor(mask,device=self.device)[None,None] for mask in self.masks]
        k = torch.tensor([1.,4.,6.,4.,1.],device=self.device,dtype=torch.float32)/16
        self.kernel = (k[:,None]*k[None,:])[None,None].repeat(4,1,1,1)
        self.grids = {}

    def set_border_trim(self,border_trim):
        if self.border_trim == border_trim:
            return
        super().set_border_trim(border_trim)
        self.masks = [self.torch.as_tensor(mask,device=self.device)[None,None] for mask in self.masks]

    def normalized_grid(self,u,v,hw):
        torch = self.torch
        h,w = hw
        return torch.stack([u*(2/max(w-1,1))-1,v*(2/max(h-1,1))-1],dim=-1)[None]

    def render(self,images,homographies,quad,out_hw,residuals=None,download_weights=True,layer_opacities=None):
        torch = self.torch
        f = torch.nn.functional
        h,w = out_hw
        target = cv2.getPerspectiveTransform(quad.astype(np.float32),corners(out_hw).astype(np.float32))
        if (h,w) not in self.grids:
            y,x = torch.meshgrid(torch.arange(h,device=self.device,dtype=torch.float32),
                                 torch.arange(w,device=self.device,dtype=torch.float32),indexing='ij')
            self.grids[h,w] = x,y
        x,y = self.grids[h,w]
        with torch.no_grad():
            color = torch.zeros((1,3,h,w),device=self.device,dtype=torch.float32)
            weights = torch.zeros_like(color)
            for i,(image,source_to_long,mask) in enumerate(zip(images,homographies,self.masks)):
                opacity = 1. if layer_opacities is None else layer_opacities[i]
                if source_to_long is None or opacity <= 0:
                    continue
                mask = mask*opacity if opacity < 1. else mask
                matrix = target@source_to_long
                inverse = np.linalg.inv(matrix)
                inv = torch.as_tensor(inverse,device=self.device,dtype=torch.float32)
                denominator = inv[2,0]*x+inv[2,1]*y+inv[2,2]
                valid = torch.isfinite(denominator)&(denominator > 1e-8)
                safe = torch.where(valid,denominator,torch.ones_like(denominator))
                u = (inv[0,0]*x+inv[0,1]*y+inv[0,2])/safe
                v = (inv[1,0]*x+inv[1,1]*y+inv[1,2])/safe
                reliability = valid[None,None].float()
                correction = residuals[i] if residuals is not None else None
                if correction is not None:
                    sx,sy = correction['scale'][0,0],correction['scale'][1,1]
                    flow = torch.as_tensor(correction['flow'],device=self.device).permute(2,0,1)[None]
                    confidence = torch.as_tensor(correction['confidence'],device=self.device)[None,None]
                    flow_grid = self.normalized_grid(u*sx,v*sy,correction['confidence'].shape)
                    offset = f.grid_sample(flow,flow_grid,mode='bilinear',padding_mode='zeros',align_corners=True)
                    flow_confidence = f.grid_sample(confidence,flow_grid,mode='bilinear',padding_mode='zeros',align_corners=True).clamp(0,1)
                    # Preserve detail opacity: uncertainty only attenuates its
                    # local displacement, returning to global alignment if zero.
                    u,v = u+offset[0,0]*flow_confidence[0,0]/sx,v+offset[0,1]*flow_confidence[0,0]/sy
                native = torch.from_numpy(np.ascontiguousarray(image)).to(self.device).permute(2,0,1)[None].float()/255
                linear = torch.where(native <= .04045,native/12.92,((native+.055)/1.055).pow(2.4))
                premultiplied = torch.cat([linear*mask,mask],dim=1)
                q = inverse@np.array([w/2,h/2,1.])
                jac = (inverse[:2,:2]*q[2]-q[:2,None]*inverse[2,:2])/max(q[2]**2,1e-12)
                shrink = np.sqrt(abs(np.linalg.det(jac)))
                level = max(0,int(np.floor(np.log2(max(shrink,1.)))))
                mip_scale = 1.
                for _ in range(min(level,8)):
                    if min(premultiplied.shape[-2:]) < 16:
                        break
                    premultiplied = f.conv2d(f.pad(premultiplied,(2,2,2,2),mode='reflect'),self.kernel,stride=2,groups=4)
                    mip_scale *= 2
                grid = self.normalized_grid(u/mip_scale,v/mip_scale,premultiplied.shape[-2:])
                warped = f.grid_sample(premultiplied,grid,mode='bilinear',padding_mode='zeros',align_corners=True)
                warped = warped*reliability
                a = warped[:,3:4].clamp(0,1)
                color = warped[:,:3]+color*(1-a)
                weights = weights*(1-a)
                weights[:,i:i+1] += a
            coverage = weights.sum(dim=1,keepdim=True)
            color = (color/coverage.clamp_min(1e-8)).clamp(0,1)
            weights = weights/coverage.clamp_min(1e-8)
            srgb = torch.where(color <= .0031308,color*12.92,1.055*color.pow(1/2.4)-.055)
            rgb = srgb.mul(255).round().clamp(0,255).byte()[0].permute(1,2,0).cpu().numpy()
            fraction = float((coverage > 1e-8).float().mean().item())
            weight_image = weights[0].permute(1,2,0).cpu().numpy() if download_weights else None
        return rgb,weight_image,fraction
