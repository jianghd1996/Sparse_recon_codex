"""Resident XYZRGB point cloud with PyTorch CUDA Z-buffer rasterization."""
import numpy as np

PROJECTION_CHUNK_SIZE = 1_000_000
MIN_PIXEL_RADIUS = 1.5
MAX_PIXEL_RADIUS = 8.0


class TorchPointRenderer:
    """Rasterize point layers, with optional valid-region replacement priority.

    CUDA is required by default. An explicit CPU device is supported for numerical
    regression tests only; production never silently falls back to CPU rendering.
    Finer sources normally use a same-surface depth tolerance. An exclusive
    replacement source owns covered interior pixels regardless of coarse depth.
    Borders and pixels without finer coverage retain nearest-Z behavior.
    """
    def __init__(self, points, colors, device=None, chunk_size=PROJECTION_CHUNK_SIZE,
                 world_radii=None, source_ids=None, replacement_regions=None,
                 replacement_depth_tolerance=0.01):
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
        if replacement_depth_tolerance < 0:
            raise ValueError("Replacement depth tolerance must be nonnegative")
        self.replacement_depth_tolerance = replacement_depth_tolerance
        self.layer_count = 1
        self.source_ids = None
        if source_ids is not None:
            labels = np.asarray(source_ids,dtype=np.int64).reshape(-1)
            if len(labels) != len(points) or (labels < 0).any():
                raise ValueError("Expected one nonnegative source label per point")
            self.layer_count = max(1,int(labels.max())+1) if len(labels) else 1
            self.source_ids = torch.as_tensor(labels,device=device,dtype=torch.int64)
        self.replacement_regions = {}
        for label,region in (replacement_regions or {}).items():
            if self.source_ids is None:
                raise ValueError("Replacement regions require source labels")
            label = int(label)
            self.layer_count = max(self.layer_count,label+1)
            self.replacement_regions[label] = dict(
                extrinsic=torch.as_tensor(region["extrinsic"],device=device,dtype=torch.float32),
                intrinsic=torch.as_tensor(region["intrinsic"],device=device,dtype=torch.float32),
                image_hw=region["image_hw"],feather_fraction=region["feather_fraction"],
                exclusive=bool(region.get("exclusive",False)))
        self.chunk_size = chunk_size
        self.buffers = {}
        self.pixel_grids = {}

    def close(self):
        self.points,self.colors = None,None
        self.world_radii = None
        self.source_ids = None
        self.replacement_regions.clear()
        self.buffers.clear()
        self.pixel_grids.clear()

    def source_map(self, image_hw):
        """Source labels of the last render at this size; -1 denotes no coverage."""
        import torch
        h,w = map(int,image_hw)
        if self.points is None or (h,w) not in self.buffers:
            raise RuntimeError("Render the image before requesting its source map")
        winner = self.buffers[h,w][1]
        labels = (self.source_ids[winner.clamp_min(0)] if self.source_ids is not None and self.count
                  else torch.zeros_like(winner))
        return torch.where(winner >= 0,labels,-1).reshape(h,w).cpu().numpy().astype(np.int16)

    def _core_mask(self, region, extrinsic, intrinsic, image_hw, depth):
        """Project the actual candidate surface into the finer source's interior."""
        import torch

        h,w = image_hw
        if (h,w) not in self.pixel_grids:
            flat = torch.arange(h*w,device=self.device,dtype=torch.int64)
            self.pixel_grids[h,w] = ((flat%w).float(),(flat//w).float())
        u,v = self.pixel_grids[h,w]
        inv = torch.linalg.inv(intrinsic)
        z = torch.where(torch.isfinite(depth),depth,0)
        x = (inv[0,0]*u+inv[0,1]*v+inv[0,2])*z
        y = (inv[1,0]*u+inv[1,1]*v+inv[1,2])*z
        source_e = region["extrinsic"]
        relative_r = source_e[:3,:3]@extrinsic[:3,:3].T
        relative_t = source_e[:3,3]-relative_r@extrinsic[:3,3]
        sx = relative_r[0,0]*x+relative_r[0,1]*y+relative_r[0,2]*z+relative_t[0]
        sy = relative_r[1,0]*x+relative_r[1,1]*y+relative_r[1,2]*z+relative_t[1]
        sz = relative_r[2,0]*x+relative_r[2,1]*y+relative_r[2,2]*z+relative_t[2]
        k = region["intrinsic"]
        denominator = k[2,0]*sx+k[2,1]*sy+k[2,2]*sz
        source_u = (k[0,0]*sx+k[0,1]*sy+k[0,2]*sz)/denominator
        source_v = (k[1,0]*sx+k[1,1]*sy+k[1,2]*sz)/denominator
        sh,sw = region["image_hw"]
        margin = max(1.,region["feather_fraction"]*min(sh,sw))
        return (torch.isfinite(depth)&(sz > 1e-6)&torch.isfinite(source_u)&torch.isfinite(source_v)&
                (source_u >= margin)&(source_u <= sw-1-margin)&
                (source_v >= margin)&(source_v <= sh-1-margin))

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
                    torch.empty((self.layer_count,h*w),device=self.device,dtype=torch.float32),
                    torch.empty(h*w,device=self.device,dtype=torch.int64))
            layer_depths,winner = self.buffers[h,w]
            layer_depths.fill_(float("inf"))
            flattened_depth = layer_depths.reshape(-1)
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
                layers = self.source_ids[point_ids] if self.source_ids is not None else None
                for dx,dy in offsets(bound):
                    sx,sy = px+dx,py+dy
                    inside = (sx >= 0)&(sx < w)&(sy >= 0)&(sy < h)
                    if screen is not None:
                        inside = inside & ((dx-sub_u).square()+(dy-sub_v).square() <= screen.square())
                    flat = (sy*w+sx).clamp(0,h*w-1)
                    values = torch.where(inside,depths,float("inf"))
                    depth_index = flat if layers is None else flat+layers*h*w
                    flattened_depth.scatter_reduce_(0,depth_index,values,reduce="amin",include_self=True)
            global_depth = layer_depths.min(dim=0).values
            zbuffer = global_depth.clone() if self.replacement_regions else global_depth
            preferred = torch.full((h*w,),-1,device=self.device,dtype=torch.int64)
            for layer,region in sorted(self.replacement_regions.items()):
                candidate = layer_depths[layer]
                core = self._core_mask(region,e,k,(h,w),candidate)
                eligible = core if region["exclusive"] else (
                    core & (candidate <= global_depth*(1+self.replacement_depth_tolerance)))
                preferred[eligible] = layer
                zbuffer[eligible] = candidate[eligible]
            for px,py,depths,point_ids,bound,sub_u,sub_v,screen in chunks:
                layers = self.source_ids[point_ids] if self.source_ids is not None else None
                for dx,dy in offsets(bound):
                    sx,sy = px+dx,py+dy
                    inside = (sx >= 0)&(sx < w)&(sy >= 0)&(sy < h)
                    if screen is not None:
                        inside = inside & ((dx-sub_u).square()+(dy-sub_v).square() <= screen.square())
                    flat = (sy*w+sx).clamp(0,h*w-1)
                    nearest = inside & (depths == zbuffer[flat])
                    if layers is not None:
                        nearest = nearest & ((preferred[flat] < 0)|(layers == preferred[flat]))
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
