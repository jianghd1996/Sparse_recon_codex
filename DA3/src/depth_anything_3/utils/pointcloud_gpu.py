"""Resident XYZRGB point cloud with PyTorch CUDA Z-buffer rasterization."""
import numpy as np

PROJECTION_CHUNK_SIZE = 1_000_000
MIN_PIXEL_RADIUS = 1.5
MAX_PIXEL_RADIUS = 8.0


class TorchPointRenderer:
    """Project once per chunk, reduce nearest Z, then choose the last equal-Z point.

    CUDA is required by default. An explicit CPU device is supported for numerical
    regression tests only; production never silently falls back to CPU rendering.
    """
    def __init__(self, points, colors, device=None, chunk_size=PROJECTION_CHUNK_SIZE,
                 world_radii=None):
        import torch

        if device is None:
            if not torch.cuda.is_available():
                raise RuntimeError("GPU point-cloud rendering requires CUDA; no CPU fallback")
            device = torch.device("cuda",torch.cuda.current_device())
        device = torch.device(device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"CUDA renderer requested on {device}, but CUDA is unavailable")
        if points.ndim != 2 or points.shape[1] != 3 or colors.shape != points.shape:
            raise ValueError("Expected matching Nx3 XYZ and RGB arrays")
        if chunk_size < 1:
            raise ValueError("Projection chunk size must be positive")
        self.device = device
        self.points = torch.as_tensor(points,device=device,dtype=torch.float32).contiguous()
        self.colors = torch.as_tensor(colors,device=device,dtype=torch.uint8).contiguous()
        self.device = self.points.device  # resolve an unspecified CUDA index for logs
        if world_radii is not None:
            world_radii = np.asarray(world_radii).reshape(-1)
            if len(world_radii) != len(points) or not np.isfinite(world_radii).all() or (world_radii <= 0).any():
                raise ValueError("Expected one finite positive world radius per point")
            self.world_radii = torch.as_tensor(world_radii,device=device,dtype=torch.float32)
        else:
            self.world_radii = None
        self.count = len(points)
        self.chunk_size = chunk_size
        self.buffers = {}

    def close(self):
        self.points,self.colors = None,None
        self.world_radii = None
        self.buffers.clear()

    def render(self, extrinsic, intrinsic, image_hw, radius=1, download_depth=True):
        import torch

        if self.points is None:
            raise RuntimeError("Point renderer is closed")
        if not isinstance(radius,(int,np.integer)) or radius < 0:
            raise ValueError("Point radius must be a nonnegative integer")
        h,w = map(int,image_hw)
        if min(h,w) < 1:
            raise ValueError("Render dimensions must be positive")
        with torch.no_grad():
            e = torch.as_tensor(extrinsic,device=self.device,dtype=torch.float32)
            k = torch.as_tensor(intrinsic,device=self.device,dtype=torch.float32)
            if (h,w) not in self.buffers:
                self.buffers[h,w] = (
                    torch.empty(h*w,device=self.device,dtype=torch.float32),
                    torch.empty(h*w,device=self.device,dtype=torch.int64))
            zbuffer,winner = self.buffers[h,w]
            zbuffer.fill_(float("inf"))
            winner.fill_(-1)
            chunks = []
            boundary = MAX_PIXEL_RADIUS if self.world_radii is not None else radius
            def offsets(bound):
                return [(dx,dy) for dy in range(-bound,bound+1) for dx in range(-bound,bound+1)]
            for start in range(0,self.count,self.chunk_size):
                p = self.points[start:start+self.chunk_size]
                # Elementwise 3x3 projection avoids TF32-dependent camera rounding.
                x = p[:,0]*e[0,0] + p[:,1]*e[0,1] + p[:,2]*e[0,2] + e[0,3]
                y = p[:,0]*e[1,0] + p[:,1]*e[1,1] + p[:,2]*e[1,2] + e[1,3]
                z = p[:,0]*e[2,0] + p[:,1]*e[2,1] + p[:,2]*e[2,2] + e[2,3]
                denominator = x*k[2,0] + y*k[2,1] + z*k[2,2]
                u = (x*k[0,0] + y*k[0,1] + z*k[0,2])/denominator
                v = (x*k[1,0] + y*k[1,1] + z*k[1,2])/denominator
                valid = (torch.isfinite(u)&torch.isfinite(v)&torch.isfinite(z)&(z > 1e-6)&
                         (u >= -boundary-.5)&(u < w+boundary-.5)&
                         (v >= -boundary-.5)&(v < h+boundary-.5))
                ids = torch.nonzero(valid,as_tuple=False).flatten()
                if ids.numel() == 0:
                    continue
                px = torch.round(u[ids]).to(torch.int64)
                py = torch.round(v[ids]).to(torch.int64)
                depths = z[ids]
                point_ids = ids+start
                if self.world_radii is None:
                    groups = [(px,py,depths,point_ids,radius,None,None,None)]
                else:
                    screen = (torch.sqrt(torch.abs(k[0,0]*k[1,1]))*self.world_radii[point_ids]/depths).clamp(
                        MIN_PIXEL_RADIUS,MAX_PIXEL_RADIUS)
                    bins = torch.ceil(screen).to(torch.int64)
                    groups = []
                    for bound in range(1,int(bins.max().item())+1):
                        group = torch.nonzero(bins == bound,as_tuple=False).flatten()
                        if group.numel() == 0:
                            continue
                        groups.append((px[group],py[group],depths[group],point_ids[group],bound,
                                       u[ids[group]]-px[group],v[ids[group]]-py[group],screen[group]))
                chunks.extend(groups)
            for px,py,depths,point_ids,bound,sub_u,sub_v,screen in chunks:
                for dx,dy in offsets(bound):
                    sx,sy = px+dx,py+dy
                    inside = (sx >= 0)&(sx < w)&(sy >= 0)&(sy < h)
                    if screen is not None:
                        inside = inside & ((dx-sub_u).square()+(dy-sub_v).square() <= screen.square())
                    flat = (sy*w+sx).clamp(0,h*w-1)
                    values = torch.where(inside,depths,float("inf"))
                    zbuffer.scatter_reduce_(0,flat,values,reduce="amin",include_self=True)
            for px,py,depths,point_ids,bound,sub_u,sub_v,screen in chunks:
                for dx,dy in offsets(bound):
                    sx,sy = px+dx,py+dy
                    inside = (sx >= 0)&(sx < w)&(sy >= 0)&(sy < h)
                    if screen is not None:
                        inside = inside & ((dx-sub_u).square()+(dy-sub_v).square() <= screen.square())
                    flat = (sy*w+sx).clamp(0,h*w-1)
                    nearest = inside & (depths == zbuffer[flat])
                    values = torch.where(nearest,point_ids,-1)
                    winner.scatter_reduce_(0,flat,values,reduce="amax",include_self=True)
            if self.count:
                rgb = self.colors[winner.clamp_min(0)]
                rgb = torch.where((winner >= 0)[:,None],rgb,0)
            else:
                rgb = torch.zeros((h*w,3),device=self.device,dtype=torch.uint8)
            image = rgb.reshape(h,w,3).cpu().numpy()
            depth = zbuffer.reshape(h,w).cpu().numpy().copy() if download_depth else None
            return image,depth
