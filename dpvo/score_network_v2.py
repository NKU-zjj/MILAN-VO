import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter_mean, scatter_max, scatter_add
import math
import os
from torch_cluster import radius

class LayerNorm2d(nn.Module):
    def __init__(self, num_channels, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        var = x.var(dim=(1, 2, 3), keepdim=True, unbiased=False)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return x * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)


class LightweightScoreNetwork(nn.Module):
    def __init__(self, img_feat_dim=384, point_attr_dim=2, hidden_dim=64):
        super().__init__()
        self.img_feat_dim = img_feat_dim
        self.point_attr_dim = point_attr_dim
        self.hidden_dim = hidden_dim
        
        self.point_encoder = nn.Sequential(
            nn.LayerNorm(point_attr_dim),
            nn.Linear(point_attr_dim, 32), 
            nn.ReLU(inplace=True), 
            nn.Linear(32, hidden_dim),
            nn.LayerNorm(hidden_dim) 
        )
        
        self.local_attn = GlobalMapAttention(
            in_dim=hidden_dim, 
            out_dim=hidden_dim, 
            heads=2,
            radius=1.0 
        )
        
        self.img_backbone = nn.Sequential(
            nn.Conv2d(img_feat_dim, 128, 1),
            nn.GroupNorm(8, 128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, hidden_dim, 3, padding=1),
            nn.GroupNorm(8, hidden_dim),
            nn.ReLU(inplace=True)
        )
        
        self.point_backbone = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1, groups=8),
            nn.GroupNorm(8, hidden_dim),
            nn.ReLU(inplace=True)
        )
        
        self.gaussian_splat = SelectiveGaussianSplatting(
            feat_dim=hidden_dim,
            sigma=5.0
        )

        self.img_align = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 1),
            LayerNorm2d(hidden_dim),
            nn.ReLU(inplace=True)
        )

        self.point_align = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 1),
            LayerNorm2d(hidden_dim),
            nn.ReLU(inplace=True)
        )
        
        self.gated_fusion = SceneAdaptiveFusion(hidden_dim)
        
        self.spatial_guide = SpatialDistributionGuide(hidden_dim)
        
        self.heatmap_head = nn.Sequential(
            nn.Conv2d(hidden_dim, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1)
        )

        self._init_weights() 
        nn.init.xavier_normal_(self.heatmap_head[-1].weight, gain=0.01)
        nn.init.constant_(self.heatmap_head[-1].bias, -5.0)
    
    def _init_weights(self):
        for m in self.modules(): 
            if isinstance(m, nn.Linear): 
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None: 
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, img_features, all_point_coords, all_point_attrs, visible_mask, all_point_3d_coords):
        with torch.inference_mode():
            PROFILE = getattr(self, '_profile_enabled', True)
            if PROFILE:
                if not hasattr(self, '_sub_events'):
                    self._sub_events = {}
                def _ev(name):
                    s = torch.cuda.Event(enable_timing=True)
                    e = torch.cuda.Event(enable_timing=True)
                    s.record()
                    self._sub_events.setdefault(name, []).append((s, e))
                    return e

            C, H, W = img_features.shape
            M = all_point_coords.shape[0]
            device = img_features.device
            _ABL = os.environ.get('ABL', 'full')

            if PROFILE: e1 = _ev('1_img_backbone')
            img_feat = self.img_backbone(img_features.unsqueeze(0))
            if PROFILE: e1.record()

            if M == 0 or visible_mask.sum() == 0:
                point_feat_map = torch.zeros(1, self.hidden_dim, H, W, device=device)
                coverage_mask = torch.zeros(H, W, device=device)
            else:
                if PROFILE: e2 = _ev('2_point_encoder')
                all_point_feats = self.point_encoder(all_point_attrs)
                if PROFILE: e2.record()

                if PROFILE: e3 = _ev('3_local_attn')
                if _ABL != 'no_attn':
                    all_point_feats = self.local_attn(
                        all_point_feats, all_point_coords, visible_mask, all_point_3d_coords
                    )
                if PROFILE: e3.record()

                if PROFILE: e4 = _ev('4_gaussian_splat')
                _old_sigma = self.gaussian_splat.sigma
                if _ABL == 'no_diffusion':
                    self.gaussian_splat.sigma = 0.2 
                point_feat_map, coverage_mask = self.gaussian_splat(
                    all_point_feats, all_point_coords, visible_mask, (H, W)
                )
                self.gaussian_splat.sigma = _old_sigma
                if PROFILE: e4.record()

                point_feat_map = point_feat_map * coverage_mask.unsqueeze(0).unsqueeze(0)

                if PROFILE: e5 = _ev('5_point_backbone')
                point_feat_map = self.point_backbone(point_feat_map)
                if PROFILE: e5.record()

            if PROFILE: e6 = _ev('6_align_and_fuse')
            img_feat_aligned = self.img_align(img_feat)
            point_feat_map_aligned = self.point_align(point_feat_map)
            if _ABL == 'no_fusion':
                fused = img_feat_aligned + point_feat_map_aligned
            else:
                fused = self.gated_fusion(img_feat_aligned, point_feat_map_aligned)
            if PROFILE: e6.record()

            if PROFILE: e7 = _ev('7_spatial_guide_head')
            if _ABL == 'no_refine':
                pass
            elif _ABL == 'no_supp':
                fused = fused + self.spatial_guide.peak_detector(fused)
            else:
                fused = self.spatial_guide(fused)
            heatmap = self.heatmap_head(fused)
            heatmap = torch.sigmoid(heatmap)
            if PROFILE: e7.record()

            return heatmap.squeeze(1)

class SceneAdaptiveFusion(nn.Module):
    def __init__(self, dim):
        super().__init__()
        
        self.scene_gate = nn.Sequential(
            nn.Conv2d(dim, dim // 2, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(dim // 2, 1, 1),
            nn.Sigmoid() 
        )
        
        self.update_gate = nn.Sequential(
            nn.Conv2d(dim * 2, dim, 3, padding=1),
            nn.Sigmoid()
        )
        
        self.feature_transform = nn.Sequential(
            nn.Conv2d(dim * 2, dim, 3, padding=1),
            nn.GroupNorm(8, dim),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, img_feat, point_feat):
        content_importance = self.scene_gate(img_feat) 
        img_prior = img_feat * content_importance
        z = self.update_gate(torch.cat([img_prior, point_feat], dim=1))
        candidate = self.feature_transform(torch.cat([img_prior, point_feat], dim=1))
        fused = (1 - z) * img_prior + z * candidate
        return fused


class AdaptiveFusion(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.weight_net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 1, 1),
            nn.Sigmoid()
        )
        
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(hidden_dim * 2, hidden_dim, 3, padding=1, groups=8), 
            nn.GroupNorm(8, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1, groups=8), 
            nn.GroupNorm(8, hidden_dim) 
        )
    
    def forward(self, img_feat, point_feat_map, coverage_mask):
        B, C, H, W = img_feat.shape
        weight = self.weight_net(coverage_mask.unsqueeze(0).unsqueeze(0))  # [H, W] -> [1, 1, H, W] -> [1, 1, H, W]

        weighted_img = img_feat * (1.0 + 0.5 * (1 - weight)) 
        weighted_point = point_feat_map * weight 
        
        concat = torch.cat([weighted_img, weighted_point], dim=1)
        fused = self.fusion_conv(concat)
        
        fused = fused + img_feat 

        return fused

class GlobalMapAttention(nn.Module):
    def __init__(self, in_dim, out_dim, heads=2, radius=1.0):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.heads = heads
        self.radius = radius
        self.head_dim = out_dim // heads

        self.q_proj = nn.Linear(in_dim, out_dim) 
        self.k_proj = nn.Linear(in_dim, out_dim) 
        self.v_proj = nn.Linear(in_dim, out_dim) 
        self.out_proj = nn.Linear(out_dim, out_dim) 
        
        self.pos_encoder = nn.Sequential(
            nn.Linear(3, out_dim),
            nn.ReLU(), 
            nn.Linear(out_dim, out_dim) 
        )
    
    def forward(self, all_feats, all_coords, visible_mask, all_coords_3d):
        M = all_feats.shape[0]
        device = all_feats.device
        dtype_in = all_feats.dtype 

        if M == 0 or visible_mask.sum() == 0:
            return all_feats

        visible_indices = visible_mask.nonzero(as_tuple=False).squeeze(-1)
        N_vis = visible_indices.shape[0]

        K_all = self.k_proj(all_feats).view(M, self.heads, self.head_dim)
        V_all = self.v_proj(all_feats).view(M, self.heads, self.head_dim)
        Q_vis = self.q_proj(all_feats[visible_indices]).view(N_vis, self.heads, self.head_dim)

        vis_coords_3d = all_coords_3d[visible_indices]

        from torch_cluster import radius
        MAX_NEIGHBORS = 64
        edge_idx = radius(
            all_coords_3d.float().contiguous(),
            vis_coords_3d.float().contiguous(),
            r=self.radius,
            max_num_neighbors=MAX_NEIGHBORS,
        )

        if edge_idx.shape[1] == 0:
            return all_feats

        query_idx = edge_idx[0]
        neighbor_idx = edge_idx[1]

        sort_key = query_idx.long() * (M + 1) + neighbor_idx.long()
        perm = torch.argsort(sort_key)
        query_idx = query_idx[perm]
        neighbor_idx = neighbor_idx[perm]

        rel_pos = vis_coords_3d[query_idx] - all_coords_3d[neighbor_idx]
        pos_enc = self.pos_encoder(rel_pos).view(-1, self.heads, self.head_dim)

        Q_edge = Q_vis[query_idx]
        K_edge = K_all[neighbor_idx]
        V_edge = V_all[neighbor_idx]

        attn_scores = (Q_edge.float() * (K_edge.float() + pos_enc.float())).sum(dim=-1)
        attn_scores = attn_scores / math.sqrt(self.head_dim)
        attn_weights = scatter_softmax(attn_scores, query_idx, dim=0, num_nodes=N_vis)

        weighted_V = V_edge.float() * attn_weights.unsqueeze(-1)
        aggregated = torch.zeros(N_vis, self.heads, self.head_dim, device=device, dtype=torch.float32)
        aggregated = scatter_mean(weighted_V, query_idx, dim=0, out=aggregated)

        aggregated = aggregated.to(dtype_in).view(N_vis, -1)
        output_vis = self.out_proj(aggregated)

        if self.in_dim == self.out_dim:
            output_vis = output_vis + all_feats[visible_indices]

        updated_feats = all_feats.clone()
        updated_feats[visible_indices] = output_vis
        return updated_feats

class SelectiveGaussianSplatting(nn.Module):
    def __init__(self, feat_dim, sigma=5.0):
        super().__init__()  
        self.feat_dim = feat_dim 
        self.sigma = sigma 
    
    def forward(self, all_point_feats, all_point_coords, visible_mask, out_size):
        H, W = out_size
        device = all_point_feats.device
        dtype = all_point_feats.dtype
        
        visible_indices = visible_mask.nonzero(as_tuple=False).squeeze(-1)
        if len(visible_indices) == 0:
            return (torch.zeros(1, self.feat_dim, H, W, device=device, dtype=dtype),
                    torch.zeros(H, W, device=device, dtype=dtype))
        
        point_feats = all_point_feats[visible_indices]    # [N, C]
        point_coords = all_point_coords[visible_indices]  # [N, 2]
        N = point_feats.shape[0]
        C = self.feat_dim
        
        sigma = self.sigma
        kernel_size = int(4 * sigma)
        inv_2sigma2 = 1.0 / (2.0 * sigma * sigma)
        
        px_int = point_coords[:, 0].long()       # [N]
        py_int = point_coords[:, 1].long()
        
        K = 2 * kernel_size + 1                   # 41
        offs = torch.arange(-kernel_size, kernel_size + 1, device=device)  # [K]
        dy_grid, dx_grid = torch.meshgrid(offs, offs, indexing='ij')       # [K, K]
        
        gy = (py_int.view(-1, 1, 1) + dy_grid.view(1, K, K)).view(N, -1)   # [N, K*K]
        gx = (px_int.view(-1, 1, 1) + dx_grid.view(1, K, K)).view(N, -1)
        
        in_bounds = (gy >= 0) & (gy < H) & (gx >= 0) & (gx < W)            # [N, K*K]
        
        real_x = point_coords[:, 0].view(-1, 1)   # [N, 1]
        real_y = point_coords[:, 1].view(-1, 1)
        dist_sq = (gx.float() - real_x) ** 2 + (gy.float() - real_y) ** 2  # [N, K*K]
        
        weights = torch.exp(-dist_sq * inv_2sigma2)
        in_kernel = (dist_sq <= kernel_size * kernel_size)
        weights = weights * (in_bounds & in_kernel).to(weights.dtype)
        weights = weights.to(dtype)                                          
        
        gy_safe = gy.clamp(0, H - 1)
        gx_safe = gx.clamp(0, W - 1)
        linear_idx = (gy_safe * W + gx_safe)                                 # [N, K*K]
        
        weighted_feats = weights.unsqueeze(-1) * point_feats.unsqueeze(1)    # [N, K*K, C]
        
        feat_map_flat = torch.zeros(H * W, C, device=device, dtype=dtype)
        feat_map_flat.index_add_(0, linear_idx.view(-1), weighted_feats.view(-1, C))
        
        weight_map_flat = torch.zeros(H * W, device=device, dtype=dtype)
        weight_map_flat.index_add_(0, linear_idx.view(-1), weights.view(-1))
        
        feat_map = (feat_map_flat / (weight_map_flat.unsqueeze(-1) + 1e-8)).T.contiguous().view(1, C, H, W)
        weight_map = weight_map_flat.view(H, W)
        coverage_mask = torch.clamp(weight_map / (N / (H * W)), 0, 1)
        
        return feat_map, coverage_mask
    
class SpatialDistributionGuide(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__() 
        self.peak_detector = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1, groups=8),
            nn.GroupNorm(8, hidden_dim), 
            nn.ReLU(), 
            nn.Conv2d(hidden_dim, hidden_dim, 1),
        )
        self.suppression_net = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim // 2, 1), 
            nn.ReLU(),
            nn.Conv2d(hidden_dim // 2, hidden_dim, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        peaks = self.peak_detector(x) 
        suppression = self.suppression_net(peaks) 
        return x + peaks 

def scatter_softmax(src, index, dim=0, num_nodes=None):
    if num_nodes is None:  
        num_nodes = int(index.max().item()) + 1 
    
    src_max = scatter_max(src, index, dim=dim, dim_size=num_nodes)[0] 
    src_max = src_max[index]
    
    src_exp = torch.exp(src - src_max)
    
    src_exp_sum = scatter_add(src_exp, index, dim=dim, dim_size=num_nodes)
    src_exp_sum = src_exp_sum[index]
    
    return src_exp / (src_exp_sum + 1e-8)