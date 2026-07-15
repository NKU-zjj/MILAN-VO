import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from collections import OrderedDict

import torch_scatter
from torch_scatter import scatter_sum

from . import fastba
from . import altcorr
from . import lietorch
from .lietorch import SE3

from .extractor import BasicEncoder, BasicEncoder4
from .blocks import GradientClip, GatedResidual, SoftAgg

from .utils import *
from .ba import BA
from . import projective_ops as pops

autocast = torch.cuda.amp.autocast
import matplotlib.pyplot as plt
import cv2
from torch_geometric.nn import GATConv
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter_mean
from .score_network_v2 import LightweightScoreNetwork

DIM = 384

class Update(nn.Module):
    def __init__(self, p):
        super(Update, self).__init__()

        self.c1 = nn.Sequential(
            nn.Linear(DIM, DIM),
            nn.ReLU(inplace=True),
            nn.Linear(DIM, DIM))

        self.c2 = nn.Sequential(
            nn.Linear(DIM, DIM),
            nn.ReLU(inplace=True),
            nn.Linear(DIM, DIM))
        
        self.norm = nn.LayerNorm(DIM, eps=1e-3)

        self.agg_kk = SoftAgg(DIM)
        self.agg_ij = SoftAgg(DIM)

        self.gru = nn.Sequential(
            nn.LayerNorm(DIM, eps=1e-3),
            GatedResidual(DIM),
            nn.LayerNorm(DIM, eps=1e-3),
            GatedResidual(DIM),
        )

        self.corr = nn.Sequential(
            nn.Linear(2*49*p*p, DIM),
            nn.ReLU(inplace=True),
            nn.Linear(DIM, DIM),
            nn.LayerNorm(DIM, eps=1e-3),
            nn.ReLU(inplace=True),
            nn.Linear(DIM, DIM),
        )

        self.d = nn.Sequential(
            nn.ReLU(inplace=False),
            nn.Linear(DIM, 2),
            GradientClip())

        self.w = nn.Sequential(
            nn.ReLU(inplace=False),
            nn.Linear(DIM, 2),
            GradientClip(),
            nn.Sigmoid())


    def forward(self, net, inp, corr, flow, ii, jj, kk):
        """ update operator """

        net = net + inp + self.corr(corr)
        net = self.norm(net)

        ix, jx = fastba.neighbors(kk, jj)
        mask_ix = (ix >= 0).float().reshape(1, -1, 1)
        mask_jx = (jx >= 0).float().reshape(1, -1, 1)

        net = net + self.c1(mask_ix * net[:,ix])
        net = net + self.c2(mask_jx * net[:,jx])

        net = net + self.agg_kk(net, kk)
        net = net + self.agg_ij(net, ii*12345 + jj)

        net = self.gru(net)

        return net, (self.d(net), self.w(net), None)


class Patchifier(nn.Module):
    def __init__(self, patch_size=3):
        super(Patchifier, self).__init__()
        self.patch_size = patch_size
        self.fnet = BasicEncoder4(output_dim=128, norm_fn='instance')
        self.inet = BasicEncoder4(output_dim=DIM, norm_fn='none')

        self.edge_attention = EdgeDetectionNetwork(DIM)
        self.edge_sigmoid = nn.Sigmoid()

    def __image_gradient(self, images):
        gray = ((images + 0.5) * (255.0 / 2)).sum(dim=2)
        dx = gray[...,:-1,1:] - gray[...,:-1,:-1]
        dy = gray[...,1:,:-1] - gray[...,:-1,:-1]
        g = torch.sqrt(dx**2 + dy**2)
        g = F.avg_pool2d(g, 4, 4)
        return g

    def forward(self, images, patches_per_image=80, disps=None, centroid_sel_strat='RANDOM', return_color=False, candidate_points=None):
        """ extract patches from input images """
        if centroid_sel_strat == 'EDGE_PRED':
            B, N, C, H, W = images.shape
            
            edge_preds = [] 
            hidden_vectors = [] 
            for i in range(N): 
                frame_img = images[:, i]
                edge_pred, hidden_vec = self.edge_attention(frame_img)
                edge_preds.append(edge_pred.unsqueeze(1))
                hidden_vectors.append(hidden_vec.unsqueeze(1))
            edge_pred = torch.cat(edge_preds, dim=1)
            hidden_vec = torch.cat(hidden_vectors, dim=1)
            return edge_pred, hidden_vec

        elif centroid_sel_strat == 'RANDOM':
            fmap = self.fnet(images) / 4.0
            imap = self.inet(images) / 4.0
            b, n, c, h, w = fmap.shape
            P = self.patch_size

            random_x = torch.randint(1, w-1, size=[n, patches_per_image], device="cuda")
            random_y = torch.randint(1, h-1, size=[n, patches_per_image], device="cuda")
            coords = torch.stack([random_x, random_y], dim=-1).float()
            keypoint_types = torch.zeros(patches_per_image, device="cuda")

        elif centroid_sel_strat == 'EDGE_GUIDED':
            if images.dim() == 5: 
                B, N, C, H_orig, W_orig = images.shape
            else:
                B, C, H_orig, W_orig = images.shape
                N = 1

            fmap = self.fnet(images) / 4.0
            imap = self.inet(images) / 4.0
            b, n, c, h, w = fmap.shape
            P = self.patch_size

            if b > 1 or n > 1:
                raise ValueError("Edge guided sampling only supports single-frame processing")

            if candidate_points is None or len(candidate_points) == 0:
                random_x = torch.randint(1, w-1, size=[n, patches_per_image], device="cuda")
                random_y = torch.randint(1, h-1, size=[n, patches_per_image], device="cuda")
                coords = torch.stack([random_x, random_y], dim=-1).float()
                keypoint_types = torch.zeros(patches_per_image, device="cuda")
            else:                
                if len(candidate_points) >= patches_per_image:
                    num_edge = min(int(patches_per_image), len(candidate_points))
                    num_random = patches_per_image - num_edge
                    idx = torch.randperm(len(candidate_points), device="cuda")[:patches_per_image]
                    coords = candidate_points[idx]
                    coords = coords.unsqueeze(0).repeat(n, 1, 1)
                else:
                    num_edge = min(int(patches_per_image), len(candidate_points))
                    num_random = patches_per_image - num_edge
                    idx = torch.randperm(len(candidate_points), device="cuda")[:num_edge]
                    candidate_points = candidate_points[idx]
                    candidate_points = candidate_points.unsqueeze(0).repeat(n, 1, 1)
                    random_x = torch.randint(1, w-1, size=[n, num_random], device="cuda")
                    random_y = torch.randint(1, h-1, size=[n, num_random], device="cuda")
                    random_points = torch.stack([random_x, random_y], dim=-1).float()
            
                    coords = torch.cat([candidate_points, random_points], dim=1)
                keypoint_types = torch.cat([torch.ones(num_edge, device="cuda"),  
                                            torch.zeros(num_random, device="cuda")]) 

        else:
            raise NotImplementedError(f"Patch centroid selection not implemented: {centroid_sel_strat}")
        
        all_coords_feature = coords
        imap = altcorr.patchify(imap[0], all_coords_feature, 0).view(b, -1, DIM, 1, 1)
        gmap = altcorr.patchify(fmap[0], all_coords_feature, P//2).view(b, -1, 128, P, P)

        if return_color:
            clr = altcorr.patchify(images[0], 4*(all_coords_feature + 0.5), 0).view(b, -1, 3)

        if disps is None:
            disps = torch.ones(b, n, h, w, device="cuda")

        grid, _ = coords_grid_with_index(disps, device=fmap.device)
        patches = altcorr.patchify(grid[0], all_coords_feature, P//2).view(b, -1, 3, P, P)

        index = torch.arange(n, device="cuda").view(n, 1)
        index = index.repeat(1, patches_per_image).reshape(-1)

        if return_color:
            return fmap, gmap, imap, patches, index, clr, keypoint_types, all_coords_feature

        return fmap, gmap, imap, patches, index, keypoint_types, all_coords_feature

class CorrBlock:
    def __init__(self, fmap, gmap, radius=3, dropout=0.2, levels=[1,4]):
        self.dropout = dropout
        self.radius = radius
        self.levels = levels

        self.gmap = gmap
        self.pyramid = pyramidify(fmap, lvls=levels)

    def __call__(self, ii, jj, coords):
        corrs = []
        for i in range(len(self.levels)):
            corrs += [ altcorr.corr(self.gmap, self.pyramid[i], coords / self.levels[i], ii, jj, self.radius, self.dropout) ]
        return torch.stack(corrs, -1).view(1, len(ii), -1)

class EdgeDetectionNetwork(nn.Module):
    def __init__(self, in_dim=384, query_dim=128):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 64, 7, stride=2, padding=3),
            nn.GroupNorm(8, 64),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.GroupNorm(16, 128),
            nn.ReLU(),
            nn.Conv2d(128, 256, 3, stride=2, padding=1),
            nn.GroupNorm(16, 256),
            nn.ReLU(),
            nn.Conv2d(256, in_dim, 3, padding=1),
            nn.GroupNorm(16, in_dim),
            nn.ReLU()
        )
        
        self.efi = EdgeFeatureInteraction(in_dim, query_dim)
        
        self.upsample = nn.Sequential(
            nn.ConvTranspose2d(1, 32, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 1, 3, padding=1)
        )
    
    def forward(self, x):
        if x.dim() == 4: 
            B, C, H, W = x.shape
            x = x.unsqueeze(1) 
            is_single_frame = True
        else: 
            is_single_frame = False
        
        B, N, C, H, W = x.shape
        x = x.view(B*N, C, H, W)
        
        features = self.backbone(x)
        
        edge_pred, edge_attn, efi_features = self.efi(features)
        
        edge_pred = self.upsample(edge_pred)
        
        _, _, H_out, W_out = edge_pred.shape
        edge_pred = edge_pred.view(B, N, 1, H_out, W_out)

        target_h, target_w = H_out // 2, W_out // 2 
        efi_features = F.interpolate(
            efi_features, 
            size=(target_h, target_w), 
            mode='bilinear', 
            align_corners=False
        )
        
        if is_single_frame:
            edge_pred = edge_pred.squeeze(1) 
        
        return edge_pred, efi_features

class EdgeFeatureInteraction(nn.Module):
    def __init__(self, in_dim=384, query_dim=128):
        super().__init__()
        self.query_generator = nn.Sequential(
            nn.Conv2d(in_dim, query_dim, 1),
            nn.GroupNorm(8, query_dim),
            nn.ReLU()
        )
        
        self.key_proj = nn.Conv2d(in_dim, query_dim, 1)
        self.value_proj = nn.Conv2d(in_dim, in_dim, 1)
        
        self.attention = nn.Sequential(
            nn.Conv2d(in_dim, 64, 3, padding=1),
            nn.GroupNorm(8, 64),
            nn.ReLU(),
            nn.Conv2d(64, 1, 1),
            nn.Sigmoid()
        )
        
        self.residual = nn.Sequential(
            nn.Conv2d(in_dim, in_dim, 1),
            nn.GroupNorm(8, in_dim),
            nn.ReLU()
        )
        
        self.edge_enhancer = nn.Sequential(
            nn.Conv2d(in_dim, 64, 3, padding=1),
            nn.GroupNorm(8, 64),
            nn.ReLU(),
            nn.Conv2d(64, 1, 1)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                if m is self.attention[3]: 
                    nn.init.normal_(m.weight, mean=0, std=0.01)
                    nn.init.constant_(m.bias, -4.0)
                elif m is self.edge_enhancer[3]:
                    nn.init.normal_(m.weight, mean=0, std=0.01)
                    nn.init.constant_(m.bias, -4.0)
                else:
                    nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        query = self.query_generator(x)
        
        key = self.key_proj(x)
        value = self.value_proj(x)
        
        attn_scores = torch.einsum('bchw,bcxy->bhwxy', query, key)
        attn_scores = F.softmax(attn_scores.flatten(1, 2), dim=-1)
        attn_scores = attn_scores.view(query.size(0), query.size(2), query.size(3), key.size(2), key.size(3))
        
        attended_value = torch.einsum('bhwxy,bcxy->bchw', attn_scores, value)
        attended_value = attended_value.view(x.size(0), x.size(1), x.size(2), x.size(3))
        
        residual = self.residual(x)
        
        fused = attended_value + residual
        
        edge_attn = self.attention(fused)
        
        edge_pred = self.edge_enhancer(fused * edge_attn)
        
        return edge_pred, edge_attn, fused

class VONet(nn.Module):
    def __init__(self, pretrained_path=None, edge_ckpt=None, use_viewer=False):
        super(VONet, self).__init__()
        self.P = 3
        self.patchify = Patchifier(self.P)
        self.update = Update(self.P)

        self.DIM = DIM
        self.RES = 4
        self.M = 96

        if pretrained_path:
            self.load_pretrained(pretrained_path)

        if edge_ckpt:
            self.load_edge_weights(edge_ckpt)

    def load_pretrained(self, path):
        if not os.path.exists(path):
            print(f"no exist: {path}")
            return
        
        state_dict = torch.load(path)
        model_dict = self.state_dict()
        
        pretrained_dict = {}
        for k, v in state_dict.items():
            if "update.lmbda" in k or "optimizer" in k:
                continue
                
            clean_key = k.replace("module.", "")
            
            if clean_key in model_dict and model_dict[clean_key].shape == v.shape:
                pretrained_dict[clean_key] = v
        
        model_dict.update(pretrained_dict)
        self.load_state_dict(model_dict)

    def load_edge_weights(self, path):
        if not os.path.exists(path):
            print(f"no exist: {path}")
            return
        
        state_dict = torch.load(path)
        if 'edge_attention' in state_dict:
            state_dict = state_dict['edge_attention']
        
        missing, unexpected = self.patchify.edge_attention.load_state_dict(state_dict, strict=False)
        if missing:
            print(f"not found parameters: {missing}")
        if unexpected:
            print(f"Unexpected parameters: {unexpected}")

    @autocast(enabled=False)
    def forward(self, images, poses, disps, intrinsics, M=1024, STEPS=12, P=1, structure_only=False, rescale=False):
        """ Estimates SE3 or Sim3 between pair of frames """
        images = 2 * (images / 255.0) - 0.5
        intrinsics = intrinsics / 4.0
        disps = disps[:, :, 1::4, 1::4].float()

        fmap, gmap, imap, patches, ix = self.patchify(images, disps=disps)

        corr_fn = CorrBlock(fmap, gmap)

        b, N, c, h, w = fmap.shape
        p = self.P

        patches_gt = patches.clone()
        Ps = poses

        d = patches[..., 2, p//2, p//2]
        patches = set_depth(patches, torch.rand_like(d))

        kk, jj = flatmeshgrid(torch.where(ix < 8)[0], torch.arange(0,8, device="cuda"), indexing='ij')
        ii = ix[kk]

        imap = imap.view(b, -1, DIM)
        net = torch.zeros(b, len(kk), DIM, device="cuda", dtype=torch.float)
        
        Gs = SE3.IdentityLike(poses)

        if structure_only:
            Gs.data[:] = poses.data[:]

        traj = []
        bounds = [-64, -64, w + 64, h + 64]
        
        while len(traj) < STEPS:
            Gs = Gs.detach()
            patches = patches.detach()

            n = ii.max() + 1
            if len(traj) >= 8 and n < images.shape[1]:
                if not structure_only: Gs.data[:,n] = Gs.data[:,n-1]
                kk1, jj1 = flatmeshgrid(torch.where(ix  < n)[0], torch.arange(n, n+1, device="cuda"), indexing='ij')
                kk2, jj2 = flatmeshgrid(torch.where(ix == n)[0], torch.arange(0, n+1, device="cuda"), indexing='ij')

                ii = torch.cat([ix[kk1], ix[kk2], ii])
                jj = torch.cat([jj1, jj2, jj])
                kk = torch.cat([kk1, kk2, kk])

                net1 = torch.zeros(b, len(kk1) + len(kk2), DIM, device="cuda")
                net = torch.cat([net1, net], dim=1)

                if np.random.rand() < 0.1:
                    k = (ii != (n - 4)) & (jj != (n - 4))
                    ii = ii[k]
                    jj = jj[k]
                    kk = kk[k]
                    net = net[:,k]

                patches[:,ix==n,2] = torch.median(patches[:,(ix == n-1) | (ix == n-2),2])
                n = ii.max() + 1

            coords = pops.transform(Gs, patches, intrinsics, ii, jj, kk)
            coords1 = coords.permute(0, 1, 4, 2, 3).contiguous()

            corr = corr_fn(kk, jj, coords1)
            net, (delta, weight, _) = self.update(net, imap[:,kk], corr, None, ii, jj, kk)

            lmbda = 1e-4
            target = coords[...,p//2,p//2,:] + delta

            ep = 10
            for itr in range(2):
                Gs, patches = BA(Gs, patches, intrinsics, target, weight, lmbda, ii, jj, kk, 
                    bounds, ep=ep, fixedp=1, structure_only=structure_only)

            kl = torch.as_tensor(0)
            dij = (ii - jj).abs()
            k = (dij > 0) & (dij <= 2)

            coords = pops.transform(Gs, patches, intrinsics, ii[k], jj[k], kk[k])
            coords_gt, valid, _ = pops.transform(Ps, patches_gt, intrinsics, ii[k], jj[k], kk[k], jacobian=True)

            traj.append((valid, coords, coords_gt, Gs[:,:n], Ps[:,:n], kl))

        return traj