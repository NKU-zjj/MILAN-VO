import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F
import cv2
from . import altcorr, fastba, lietorch
from .lietorch import SE3
from .net import VONet
from .patchgraph import PatchGraph
from .utils import *
from . import projective_ops as pops
from pathlib import Path

import time
import os

from .unified_sampling_fast import unified_sampling_infer_fast 
try:
    import numba as nb
    from numba import njit

    @njit(cache=True, fastmath=True)
    def _greedy_nms_fixed_radius(x_arr, y_arr, valid_count, num_samples, radius_sq):
        sel_x  = np.empty(num_samples, dtype=np.float32)
        sel_y  = np.empty(num_samples, dtype=np.float32)
        sel_id = np.empty(num_samples, dtype=np.int64)
        n_sel  = 0
        for i in range(valid_count):
            if n_sel >= num_samples:
                break
            ok = True
            for j in range(n_sel):
                dx = x_arr[i] - sel_x[j]
                dy = y_arr[i] - sel_y[j]
                if dx * dx + dy * dy < radius_sq:
                    ok = False
                    break
            if ok:
                sel_id[n_sel] = i
                sel_x [n_sel] = x_arr[i]
                sel_y [n_sel] = y_arr[i]
                n_sel += 1
        return sel_id[:n_sel], n_sel

    @njit(cache=True, fastmath=True)
    def _greedy_nms_adaptive(x_arr, y_arr, valid_count,
                              pre_x, pre_y, n_pre,
                              num_need, init_radius_sq):
        out_x  = np.empty(num_need, dtype=np.float32)
        out_y  = np.empty(num_need, dtype=np.float32)
        out_id = np.empty(num_need, dtype=np.int64)
        n_out  = 0

        r_sq = init_radius_sq
        while n_out < num_need and r_sq > 2.25:
            r_sq *= 0.49

            for i in range(valid_count):
                if n_out >= num_need:
                    break
                ok = True
                for j in range(n_pre):
                    dx = x_arr[i] - pre_x[j]
                    dy = y_arr[i] - pre_y[j]
                    if dx * dx + dy * dy < r_sq:
                        ok = False
                        break
                if not ok:
                    continue
                for j in range(n_out):
                    dx = x_arr[i] - out_x[j]
                    dy = y_arr[i] - out_y[j]
                    if dx * dx + dy * dy < r_sq:
                        ok = False
                        break
                if ok:
                    out_id[n_out] = i
                    out_x [n_out] = x_arr[i]
                    out_y [n_out] = y_arr[i]
                    n_out += 1

        return out_id[:n_out], n_out

    _NUMBA_OK = True

except ImportError:
    _NUMBA_OK = False
    print("[Numba]")

mp.set_start_method('spawn', True)

autocast = torch.cuda.amp.autocast
Id = SE3.Identity(1, device="cuda")

class GPUTimer:
    def __init__(self):
        self.events = {}
    
    def start(self, name):
        if name not in self.events:
            self.events[name] = []
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        self.events[name].append((s, e))
        return e 
    
    def stop(self, end_event):
        end_event.record()
    
    def report(self):
        torch.cuda.synchronize() 
        results = {}
        for name, pairs in self.events.items():
            times = [s.elapsed_time(e) for s, e in pairs]
            results[name] = {
                'total_ms': sum(times),
                'mean_ms': sum(times) / len(times),
                'count': len(times),
            }
        return results

class LifespanManager:
    def __init__(self, pg, co_visibility):
        self.pg = pg
        self.co_visibility = co_visibility
        self.device = "cuda"

        self.max_m = self.co_visibility.shape[0]

        MAX_TOTAL_POINTS = self.pg.N * self.pg.M
        self.point2slot = torch.full((MAX_TOTAL_POINTS,), -1, dtype=torch.long, device=self.device)

        self.free_slots = torch.empty(0, dtype=torch.long, device=self.device)

        self.next_slot = 0

    def _ensure_point2slot_capacity(self, required_len: int):
        pass
    
    def update(self, camera_pos, valid_mask_local, start_idx):
        end_idx = self.pg.m
        if valid_mask_local.sum() == 0 or start_idx >= end_idx:
            return

        indices_local = torch.where(valid_mask_local)[0]
        if indices_local.numel() == 0:
            return

        self._ensure_point2slot_capacity(end_idx)

        decay_rate = 0.9 
        self.pg.regional_factor_[start_idx:end_idx] *= decay_rate
        
        point_pos = self.pg.points_[start_idx:end_idx]
        visible_points = point_pos[valid_mask_local]
        dists = torch.norm(visible_points - camera_pos[None], dim=1)
        delta = 1.0 / (1.0 + dists)
        
        temp_lifespan = self.pg.self_lifespan_[start_idx:end_idx].clone()
        temp_lifespan[valid_mask_local] += delta
        self.pg.self_lifespan_[start_idx:end_idx] = torch.clamp(temp_lifespan, max=10.0)
        
        full_points = self.pg.points_[start_idx:end_idx]
        self_life = self.pg.self_lifespan_[start_idx:end_idx]
        col_slots = self.point2slot[start_idx:end_idx]

        query_points = full_points[indices_local]

        r = 1.0
        N = query_points.shape[0]
        M = full_points.shape[0]
        
        if M == 0: return
        
        dist_matrix = torch.cdist(query_points, full_points)
        neighbor_mask = dist_matrix < r

        row_slots = col_slots[indices_local]
        weights = torch.zeros((N, M), dtype=torch.float32, device=self.device)

        valid_rows = row_slots >= 0
        valid_cols = col_slots >= 0
        if valid_rows.any() and valid_cols.any():
            valid_row_slots = row_slots[valid_rows].to(self.co_visibility.device)
            valid_col_slots = col_slots[valid_cols].to(self.co_visibility.device)
            sub = self.co_visibility[valid_row_slots][:, valid_col_slots].float()

            row_idx = torch.nonzero(valid_rows, as_tuple=True)[0]
            col_idx = torch.nonzero(valid_cols, as_tuple=True)[0]
            weights[row_idx[:, None], col_idx[None, :]] = sub

        neighbor_weights = weights * neighbor_mask
        lifespans = self_life[None, :]
        weighted_sum = (neighbor_weights * lifespans).sum(dim=1)
        total_weight = neighbor_weights.sum(dim=1)

        denom = torch.where(total_weight > 0, total_weight, torch.ones_like(total_weight))
        regional_vals = weighted_sum / denom
        regional_vals[total_weight == 0] = 0.0

        regional_all = self.pg.regional_factor_[start_idx:end_idx]
        regional_all[indices_local] = regional_vals
        self.pg.regional_factor_[start_idx:end_idx] = regional_all

        self.pg.total_lifespan_[start_idx:end_idx] = self.pg.self_lifespan_[start_idx:end_idx] + regional_all

    def prune_old_points(self, start_idx):
        if start_idx <= 0: return

        slots = self.point2slot[:start_idx]
        valid_mask = slots >= 0
        
        remove_indices = valid_mask.nonzero(as_tuple=True)[0]
        if remove_indices.numel() == 0:
            return
        
        slots_to_free = slots[valid_mask] 
        self.co_visibility[slots_to_free, :] = 0
        self.co_visibility[:, slots_to_free] = 0
        self.free_slots = torch.cat([self.free_slots, slots_to_free])
        
        self.point2slot[:start_idx][valid_mask] = -1

class DPVO:
    def __init__(self, cfg, network, edge_network, score_network_path=None, ht=480, wd=640, viz=False):
        self.cfg = cfg
        self.load_weights(network=network, edge_ckpt=edge_network)
        self.is_initialized = False
        self.enable_timing = False
        torch.set_num_threads(2)

        self.profiling_data = {
            'edge_extraction': [],
            'edge_confidence': [],
            'score_net': [],
            'lifespan_update': [],   
            'sampling': [],          
            'suppression_map': [],   
            'visualization': [],     
            'pending_update': []    
        }

        self.score_net = None
        if score_network_path and os.path.exists(score_network_path):
            self.load_score_network(score_network_path)
        else:
            print(f"No score network loaded, using default sampling strategy")

        self.M = self.cfg.PATCHES_PER_FRAME
        self.N = self.cfg.BUFFER_SIZE

        self.ht = ht    # image height
        self.wd = wd    # image width

        DIM = self.DIM
        RES = self.RES

        ### state attributes ###
        self.tlist = []
        self.counter = 0

        # keep track of global-BA calls
        self.ran_global_ba = np.zeros(100000, dtype=bool)

        ht = ht // RES
        wd = wd // RES

        # dummy image for visualization
        self.image_ = torch.zeros(self.ht, self.wd, 3, dtype=torch.uint8, device="cpu")

        self.edge_pred = []  
        self.non_max_suppression = self._non_max_suppression

        ### network attributes ###
        if self.cfg.MIXED_PRECISION:
            self.kwargs = kwargs = {"device": "cuda", "dtype": torch.half}
        else:
            self.kwargs = kwargs = {"device": "cuda", "dtype": torch.float}

        ### frame memory size ###
        self.pmem = self.mem = 36 # 32 was too small given default settings
        if self.cfg.LOOP_CLOSURE:
            self.last_global_ba = -1000 # keep track of time since last global opt
            self.pmem = self.cfg.MAX_EDGE_AGE # patch memory

        self.imap_ = torch.zeros(self.pmem, self.M, DIM, **kwargs)
        self.gmap_ = torch.zeros(self.pmem, self.M, 128, self.P, self.P, **kwargs)

        self.pg = PatchGraph(self.cfg, self.P, self.DIM, self.pmem, **kwargs)

        MAX_M = 3000
        self.co_visibility = torch.zeros((MAX_M, MAX_M), dtype=torch.int16, device="cuda")
        self.lifespan = LifespanManager(self.pg, self.co_visibility)

        # classic backend
        if self.cfg.CLASSIC_LOOP_CLOSURE:
            self.load_long_term_loop_closure()

        self.fmap1_ = torch.zeros(1, self.mem, 128, ht // 1, wd // 1, **kwargs)
        self.fmap2_ = torch.zeros(1, self.mem, 128, ht // 4, wd // 4, **kwargs)

        # feature pyramid
        self.pyramid = (self.fmap1_, self.fmap2_)

        self.viewer = None
        if viz:
            self.start_viewer()

    def load_score_network(self, path):
        from .score_network_v2 import LightweightScoreNetwork
        
        self.score_net = LightweightScoreNetwork(
            img_feat_dim=384,
            point_attr_dim=2,
            hidden_dim=64
        )
        self.score_net.cuda()
        self.score_net.half()
        self.score_net.eval()
        
        checkpoint = torch.load(path)
        
        if 'model_state_dict' in checkpoint:
            self.score_net.load_state_dict(checkpoint['model_state_dict'], strict=False)
        elif 'score_net' in checkpoint:
            self.score_net.load_state_dict(checkpoint['score_net'], strict=False)
        elif isinstance(checkpoint, dict) and any(k.startswith('point_encoder') for k in checkpoint.keys()):
            self.score_net.load_state_dict(checkpoint, strict=False)
        else:
            raise ValueError(f"Unknown checkpoint format. Keys: {checkpoint.keys() if isinstance(checkpoint, dict) else 'not a dict'}")
        
    def load_long_term_loop_closure(self):
        try:
            from .loop_closure.long_term import LongTermLoopClosure
            self.long_term_lc = LongTermLoopClosure(self.cfg, self.pg)
        except ModuleNotFoundError as e:
            self.cfg.CLASSIC_LOOP_CLOSURE = False
            print(f"WARNING: {e}")

    def load_weights(self, network=None, edge_ckpt=None):
        self.network = VONet(pretrained_path=network, edge_ckpt=edge_ckpt)

        self.DIM = self.network.DIM
        self.RES = self.network.RES
        self.P = self.network.P

        self.network.cuda()
        self.network.eval()

        import torch._dynamo
        for name, module in self.network.named_modules():
            if module.__class__.__name__ == 'SoftAgg':
                module.forward = torch._dynamo.disable(module.forward)

        try:
            self.network.update = torch.compile(
                self.network.update,
                mode='default',
                dynamic=True,
                fullgraph=False
            )
        except Exception as e:
            print(f"torch.compile failed, falling back to eager: {e}")


        try:
            self.network.patchify.fnet = torch.compile(
                self.network.patchify.fnet,
                mode='default',
                dynamic=False 
            )
            self.network.patchify.inet = torch.compile(
                self.network.patchify.inet,
                mode='default',
                dynamic=False
            )
            self.network.patchify.edge_attention = torch.compile(
                self.network.patchify.edge_attention,
                mode='default',
                dynamic=False
            )
        except Exception as e:
            print(f"patchify compile failed: {e}")

    def get_current_pose(self):
        if not self.is_initialized:
            return torch.eye(4, device="cuda", dtype=torch.float32)

        from .lietorch import SE3
        pose_se3 = SE3(self.poses[:, self.n-1:self.n]) 
        return pose_se3.matrix()[0, 0].float()

    def update_edge_confidence(self, current_pose, current_intrinsics, edge_prob, 
                           points, current_confidence, update_mode='full_update',start_idx=0):
        device = points.device
        BORDER_MARGIN = 10
        
        if isinstance(current_pose, np.ndarray):
            current_pose = torch.tensor(current_pose, dtype=torch.float32, device=device)
        else:
            current_pose = current_pose.to(dtype=torch.float32)
        
        if isinstance(current_intrinsics, np.ndarray):
            current_intrinsics = torch.tensor(current_intrinsics, dtype=torch.float32, device=device)
        else:
            current_intrinsics = current_intrinsics.to(dtype=torch.float32)
        
        fx, fy, cx, cy = current_intrinsics[0], current_intrinsics[1], current_intrinsics[2], current_intrinsics[3]
        
        R = current_pose[:3, :3]
        t = current_pose[:3, 3]
        camera_points = points @ R.T + t

        depth = camera_points[:, 2]
        
        valid_mask = depth > 0.01
        safe_depth = depth.clamp(min=0.1)

        x = (camera_points[:, 0] / safe_depth) * fx + cx
        y = (camera_points[:, 1] / safe_depth) * fy + cy
        safe_mask = (
            (x >= 0) & 
            (x < self.wd) & 
            (y >= 0) & 
            (y < self.ht)
        )
        valid_points = valid_mask & safe_mask
        projected_coords = torch.stack([x, y], dim=1)
        
        if update_mode == 'compute_only':
            return None, projected_coords, valid_points, None
        
        edge_prob = edge_prob.to(dtype=torch.float32)
        valid_idx = torch.where(valid_points)[0]           
        global_valid_idx = valid_idx + start_idx            
        
        self.pg.observation_count_1[global_valid_idx] += 1
        
        _, feat_h, feat_w = edge_prob.shape
        scale_x = self.wd / feat_w
        scale_y = self.ht / feat_h
        
        x_feat = (x / scale_x).clamp(0, feat_w-1).long()
        y_feat = (y / scale_y).clamp(0, feat_h-1).long()
        
        sampled_prob = torch.zeros_like(current_confidence, dtype=torch.float32)
        if valid_points.any():
            sampled_prob[valid_idx] = edge_prob[0, y_feat[valid_idx], x_feat[valid_idx]]
            self.pg.last_observed_[global_valid_idx] = self.counter
        
        MAX_OBS = 2
        SCALE = 2.0
        
        inc_mask = valid_points & (sampled_prob > 0.6)
        dec_mask = valid_points & (sampled_prob <= 0.6)
        
        global_inc_idx = torch.where(inc_mask)[0] + start_idx
        global_dec_idx = torch.where(dec_mask)[0] + start_idx
        
        buf = self.pg.continuous_obs_
        buf[global_inc_idx] = (buf[global_inc_idx] + 1.0).clamp_(max=float(MAX_OBS))
        buf[global_dec_idx] = (buf[global_dec_idx] - 2.0).clamp_(min=0.0)
        
        end_idx = start_idx + len(points)
        obs_norm = self.pg.continuous_obs_[start_idx:end_idx] / MAX_OBS
        continuous_conf = 1 / (1 + torch.exp(-SCALE * (obs_norm - 0.5)))
        combined_conf = continuous_conf
        
        updated_confidence = torch.where(
            valid_points, 
            combined_conf, 
            current_confidence
        )
        return updated_confidence, projected_coords, valid_points, None
    
    def update_co_visibility(self, valid_mask_local, start_idx):
        end_idx = self.pg.m
        if start_idx >= end_idx: return

        visible_local_ids = torch.where(valid_mask_local)[0]
        if visible_local_ids.numel() == 0:
            return

        visible_global_ids = visible_local_ids + start_idx

        self.lifespan._ensure_point2slot_capacity(end_idx)

        p2s = self.lifespan.point2slot
        vis_slots = p2s[visible_global_ids]
        no_slot_mask = vis_slots < 0
        to_assign = visible_global_ids[no_slot_mask]

        if to_assign.numel() > 0:
            num_need = int(to_assign.numel())
            free_count = self.lifespan.free_slots.numel()
            available = free_count + (self.co_visibility.shape[0] - self.lifespan.next_slot)

            if num_need > available:
                old = self.co_visibility.shape[0]
                expand_by = max(10000, num_need - available) 
                print(f"[WARNING] {old} -> {old + expand_by}")
                new_size = old + expand_by
                new_mat = torch.zeros((new_size, new_size), dtype=self.co_visibility.dtype, device=self.co_visibility.device)
                new_mat[:old, :old] = self.co_visibility
                self.co_visibility = new_mat
                self.lifespan.co_visibility = self.co_visibility

            take = min(free_count, num_need)
            assigned_tensors = []

            if take > 0:
                assigned_tensors.append(self.lifespan.free_slots[:take])
                self.lifespan.free_slots = self.lifespan.free_slots[take:]

            rem = num_need - take
            if rem > 0:
                start = self.lifespan.next_slot
                end = start + rem
                assigned_tensors.append(torch.arange(start, end, device=self.co_visibility.device, dtype=torch.long))
                self.lifespan.next_slot = end

            assigned_slots_t = torch.cat(assigned_tensors)
            to_assign_t = to_assign.to(self.lifespan.point2slot.device)
            self.lifespan.point2slot[to_assign_t] = assigned_slots_t

            active_n = min(int(self.pg.m), int(self.co_visibility.shape[0]))
            if active_n > 0:
                active_idx = torch.arange(active_n, device=self.co_visibility.device, dtype=torch.long)
                self.co_visibility[assigned_slots_t[:, None], active_idx[None, :]] = 0
                self.co_visibility[active_idx[:, None], assigned_slots_t[None, :]] = 0

            if not hasattr(self.lifespan, "newly_assigned_global"):
                self.lifespan.newly_assigned_global = torch.empty(0, dtype=torch.long, device=self.co_visibility.device)
            self.lifespan.newly_assigned_global = torch.cat([self.lifespan.newly_assigned_global, to_assign_t])

        slot_indices = self.lifespan.point2slot[visible_global_ids]
        valid_slot_mask = slot_indices >= 0
        if valid_slot_mask.sum() <= 1:
            return

        visible_slots = slot_indices[valid_slot_mask].to(self.co_visibility.device)
        self.co_visibility[visible_slots[:, None], visible_slots[None, :]] += 1
        self.co_visibility[visible_slots, visible_slots] -= 1

    def filter_occluded_points_zbuffer(self, valid_mask, points_3d, projected_coords, pose, 
                                    grid_size=8, depth_ratio_threshold=1.2):
        if valid_mask.sum() == 0:
            return valid_mask
        
        device = valid_mask.device
        
        if isinstance(pose, np.ndarray):
            pose_tensor = torch.tensor(pose, device=device, dtype=torch.float32)
        else:
            pose_tensor = pose.to(device=device, dtype=torch.float32)
        
        visible_indices = valid_mask.nonzero(as_tuple=True)[0]
        visible_points = points_3d[visible_indices]  # [N, 3] 
        visible_coords = projected_coords[visible_indices]  # [N, 2]
        
        R = pose_tensor[:3, :3]
        t = pose_tensor[:3, 3]
        points_cam = visible_points @ R.T + t  # [N, 3]
        depths = points_cam[:, 2] 
        
        grid_h = (self.ht + grid_size - 1) // grid_size
        grid_w = (self.wd + grid_size - 1) // grid_size
        
        cell_x = (visible_coords[:, 0] / grid_size).long().clamp(0, grid_w - 1)
        cell_y = (visible_coords[:, 1] / grid_size).long().clamp(0, grid_h - 1)
        cell_idx = cell_y * grid_w + cell_x  # [N]
        
        num_cells = grid_h * grid_w
        min_depth_per_cell = torch.full((num_cells,), float('inf'), device=device)
        min_depth_per_cell.scatter_reduce_(0, cell_idx, depths, reduce='amin', include_self=True)
        
        cell_min_depth = min_depth_per_cell[cell_idx]  # [N]
        
        depth_ratio = depths / (cell_min_depth + 1e-6)
        
        not_occluded = depth_ratio <= depth_ratio_threshold
        
        filtered_mask = valid_mask.clone()
        occluded_indices = visible_indices[~not_occluded]
        filtered_mask[occluded_indices] = False
        
        return filtered_mask

    def start_viewer(self):
        from dpviewer import Viewer

        intrinsics_ = torch.zeros(1, 4, dtype=torch.float32, device="cuda")

        self.viewer = Viewer(
            self.image_,
            self.pg.poses_,
            self.pg.points_,
            self.pg.colors_,
            intrinsics_)

    @property
    def poses(self):
        return self.pg.poses_.view(1, self.N, 7)

    @property
    def patches(self):
        return self.pg.patches_.view(1, self.N*self.M, 3, 3, 3)

    @property
    def intrinsics(self):
        return self.pg.intrinsics_.view(1, self.N, 4)

    @property
    def ix(self):
        return self.pg.index_.view(-1)

    @property
    def imap(self):
        return self.imap_.view(1, self.pmem * self.M, self.DIM)

    @property
    def gmap(self):
        return self.gmap_.view(1, self.pmem * self.M, 128, 3, 3)

    @property
    def n(self):
        return self.pg.n

    @n.setter
    def n(self, val):
        self.pg.n = val

    @property
    def m(self):
        return self.pg.m

    @m.setter
    def m(self, val):
        self.pg.m = val

    def get_pose(self, t):
        if t in self.traj:
            return SE3(self.traj[t])

        t0, dP = self.pg.delta[t]
        return dP * self.get_pose(t0)

    def terminate(self):

        if self.cfg.CLASSIC_LOOP_CLOSURE:
            self.long_term_lc.terminate(self.n)

        if self.cfg.LOOP_CLOSURE:
            self.append_factors(*self.pg.edges_loop())

        if self.pg.ii.numel() == 0 or self.pg.jj.numel() == 0:
            print("[WARN] terminate(): empty constraint graph, skip final BA")
        else:
            for _ in range(12):
                self.ran_global_ba[self.n] = False
                self.update()

        """ interpolate missing poses """
        self.traj = {}
        for i in range(self.n):
            self.traj[self.pg.tstamps_[i]] = self.pg.poses_[i]

        if self.counter == 0:
            print("[WARN] terminate(): no valid poses, return empty trajectory")
            poses = np.zeros((0, 7), dtype=np.float32)
            tstamps = np.array([], dtype=np.float64)
        else:
            poses = [self.get_pose(t) for t in range(self.counter)]
            poses = lietorch.stack(poses, dim=0)
            poses = poses.inv().data.cpu().numpy()
            tstamps = np.array(self.tlist, dtype=np.float64)

        if self.viewer is not None:
            self.viewer.join()

        edge_pred = self.edge_pred

        # Poses: x y z qx qy qz qw
        return poses, tstamps, edge_pred


    def corr(self, coords, indicies=None):
        """ local correlation volume """
        ii, jj = indicies if indicies is not None else (self.pg.kk, self.pg.jj)
        ii1 = ii % (self.M * self.pmem)
        jj1 = jj % (self.mem)
        corr1 = altcorr.corr(self.gmap, self.pyramid[0], coords / 1, ii1, jj1, 3)
        corr2 = altcorr.corr(self.gmap, self.pyramid[1], coords / 4, ii1, jj1, 3)
        return torch.stack([corr1, corr2], -1).view(1, len(ii), -1)

    def reproject(self, indicies=None):
        """ reproject patch k from i -> j """
        (ii, jj, kk) = indicies if indicies is not None else (self.pg.ii, self.pg.jj, self.pg.kk)
        coords = pops.transform(SE3(self.poses), self.patches, self.intrinsics, ii, jj, kk)
        return coords.permute(0, 1, 4, 2, 3).contiguous()

    def append_factors(self, ii, jj):
        self.pg.jj = torch.cat([self.pg.jj, jj])
        self.pg.kk = torch.cat([self.pg.kk, ii])
        self.pg.ii = torch.cat([self.pg.ii, self.ix[ii]])

        net = torch.zeros(1, len(ii), self.DIM, **self.kwargs)
        self.pg.net = torch.cat([self.pg.net, net], dim=1)

    def remove_factors(self, m, store: bool):
        assert self.pg.ii.numel() == self.pg.weight.shape[1]
        if store:
            self.pg.ii_inac = torch.cat((self.pg.ii_inac, self.pg.ii[m]))
            self.pg.jj_inac = torch.cat((self.pg.jj_inac, self.pg.jj[m]))
            self.pg.kk_inac = torch.cat((self.pg.kk_inac, self.pg.kk[m]))
            self.pg.weight_inac = torch.cat((self.pg.weight_inac, self.pg.weight[:,m]), dim=1)
            self.pg.target_inac = torch.cat((self.pg.target_inac, self.pg.target[:,m]), dim=1)
        self.pg.weight = self.pg.weight[:,~m]
        self.pg.target = self.pg.target[:,~m]

        self.pg.ii = self.pg.ii[~m]
        self.pg.jj = self.pg.jj[~m]
        self.pg.kk = self.pg.kk[~m]
        self.pg.net = self.pg.net[:,~m]
        assert self.pg.ii.numel() == self.pg.weight.shape[1]

    def motion_probe(self):
        """ kinda hacky way to ensure enough motion for initialization """
        kk = torch.arange(self.m-self.M, self.m, device="cuda")
        jj = self.n * torch.ones_like(kk)
        ii = self.ix[kk]

        net = torch.zeros(1, len(ii), self.DIM, **self.kwargs)
        coords = self.reproject(indicies=(ii, jj, kk))

        with autocast(enabled=self.cfg.MIXED_PRECISION):
            corr = self.corr(coords, indicies=(kk, jj))
            ctx = self.imap[:,kk % (self.M * self.pmem)]
            net, (delta, weight, _) = \
                self.network.update(net, ctx, corr, None, ii, jj, kk)

        return torch.quantile(delta.norm(dim=-1).float(), 0.5)

    def motionmag(self, i, j):
        k = (self.pg.ii == i) & (self.pg.jj == j)
        ii = self.pg.ii[k]
        jj = self.pg.jj[k]
        kk = self.pg.kk[k]

        flow, _ = pops.flow_mag(SE3(self.poses), self.patches, self.intrinsics, ii, jj, kk, beta=0.5)
        return flow.mean().item()

    def keyframe(self):

        i = self.n - self.cfg.KEYFRAME_INDEX - 1
        j = self.n - self.cfg.KEYFRAME_INDEX + 1
        m = self.motionmag(i, j) + self.motionmag(j, i)
 
        if m / 2 < self.cfg.KEYFRAME_THRESH:
            k = self.n - self.cfg.KEYFRAME_INDEX

            drop_start = k * self.M
            drop_end = (k + 1) * self.M
            slots_to_free = self.lifespan.point2slot[drop_start:drop_end]
            valid_slots = slots_to_free[slots_to_free >= 0]
            if valid_slots.numel() > 0:
                self.co_visibility[valid_slots, :] = 0
                self.co_visibility[:, valid_slots] = 0
                self.lifespan.free_slots = torch.cat([self.lifespan.free_slots, valid_slots])

            t0 = self.pg.tstamps_[k-1]
            t1 = self.pg.tstamps_[k]

            dP = SE3(self.pg.poses_[k]) * SE3(self.pg.poses_[k-1]).inv()
            self.pg.delta[t1] = (t0, dP)

            to_remove = (self.pg.ii == k) | (self.pg.jj == k)
            self.remove_factors(to_remove, store=False)

            self.pg.kk[self.pg.ii > k] -= self.M
            self.pg.ii[self.pg.ii > k] -= 1
            self.pg.jj[self.pg.jj > k] -= 1

            self.lifespan._ensure_point2slot_capacity(self.m + self.M)

            n_kf = self.n 
            self.pg.tstamps_[k:n_kf-1]    = self.pg.tstamps_[k+1:n_kf].copy()
            self.pg.colors_[k:n_kf-1]     = self.pg.colors_[k+1:n_kf].clone()
            self.pg.poses_[k:n_kf-1]      = self.pg.poses_[k+1:n_kf].clone()
            self.pg.patches_[k:n_kf-1]    = self.pg.patches_[k+1:n_kf].clone()
            self.pg.intrinsics_[k:n_kf-1] = self.pg.intrinsics_[k+1:n_kf].clone()

            sk = k * self.M
            sn = n_kf * self.M
            self.pg.edge_confidence_[sk:sn-self.M]   = self.pg.edge_confidence_[sk+self.M:sn].clone()
            self.pg.last_observed_[sk:sn-self.M]     = self.pg.last_observed_[sk+self.M:sn].clone()
            self.pg.observation_count_1[sk:sn-self.M] = self.pg.observation_count_1[sk+self.M:sn].clone()
            self.pg.continuous_obs_[sk:sn-self.M]    = self.pg.continuous_obs_[sk+self.M:sn].clone()
            self.pg.self_lifespan_[sk:sn-self.M]     = self.pg.self_lifespan_[sk+self.M:sn].clone()
            self.pg.regional_factor_[sk:sn-self.M]   = self.pg.regional_factor_[sk+self.M:sn].clone()
            self.pg.total_lifespan_[sk:sn-self.M]    = self.pg.total_lifespan_[sk+self.M:sn].clone()
            self.lifespan.point2slot[sk:sn-self.M]   = self.lifespan.point2slot[sk+self.M:sn].clone()

            for i in range(k, n_kf - 1):
                self.imap_[i % self.pmem]   = self.imap_[(i+1) % self.pmem]
                self.gmap_[i % self.pmem]   = self.gmap_[(i+1) % self.pmem]
                self.fmap1_[0, i % self.mem] = self.fmap1_[0, (i+1) % self.mem]
                self.fmap2_[0, i % self.mem] = self.fmap2_[0, (i+1) % self.mem]

            self.n -= 1
            self.m-= self.M

            if self.cfg.CLASSIC_LOOP_CLOSURE:
                self.long_term_lc.keyframe(k)

        to_remove = self.ix[self.pg.kk] < self.n - self.cfg.REMOVAL_WINDOW # Remove edges falling outside the optimization window
        if self.cfg.LOOP_CLOSURE:
            # ...unless they are being used for loop closure
            lc_edges = ((self.pg.jj - self.pg.ii) > 30) & (self.pg.jj > (self.n - self.cfg.OPTIMIZATION_WINDOW))
            to_remove = to_remove & ~lc_edges
        self.remove_factors(to_remove, store=True)

    def __run_global_BA(self):
        """ Global bundle adjustment
         Includes both active and inactive edges """
        full_target = torch.cat((self.pg.target_inac, self.pg.target), dim=1)
        full_weight = torch.cat((self.pg.weight_inac, self.pg.weight), dim=1)
        full_ii = torch.cat((self.pg.ii_inac, self.pg.ii))
        full_jj = torch.cat((self.pg.jj_inac, self.pg.jj))
        full_kk = torch.cat((self.pg.kk_inac, self.pg.kk))

        self.pg.normalize()
        lmbda = torch.as_tensor([1e-4], device="cuda")
        t0 = self.pg.ii.min().item()
        fastba.BA(self.poses, self.patches, self.intrinsics,
            full_target, full_weight, lmbda, full_ii, full_jj, full_kk, t0, self.n, M=self.M, iterations=2, eff_impl=True)
        self.ran_global_ba[self.n] = True

    def update(self):
        if self.pg.ii.numel() == 0 or self.pg.jj.numel() == 0:
            print("[WARN] update(): empty constraint graph, skip update")
            return
        
        with Timer("other", enabled=self.enable_timing):
            coords = self.reproject()

            with autocast(enabled=True):
                corr = self.corr(coords)
                ctx = self.imap[:, self.pg.kk % (self.M * self.pmem)]
                self.pg.net, (delta, weight, _) = \
                    self.network.update(self.pg.net, ctx, corr, None, self.pg.ii, self.pg.jj, self.pg.kk)

            lmbda = torch.as_tensor([1e-4], device="cuda")
            weight = weight.float()
            target = coords[...,self.P//2,self.P//2] + delta.float()

        self.pg.target = target
        self.pg.weight = weight

        with Timer("BA", enabled=self.enable_timing):
            try:
                # run global bundle adjustment if there exist long-range edges
                if (self.pg.ii < self.n - self.cfg.REMOVAL_WINDOW - 1).any() and not self.ran_global_ba[self.n]:
                    self.__run_global_BA()
                else:
                    t0 = self.n - self.cfg.OPTIMIZATION_WINDOW if self.is_initialized else 1
                    t0 = max(t0, 1)
                    fastba.BA(self.poses, self.patches, self.intrinsics, 
                        target, weight, lmbda, self.pg.ii, self.pg.jj, self.pg.kk, t0, self.n, M=self.M, iterations=2, eff_impl=False)
            except:
                print("Warning BA failed...")

            points = pops.point_cloud(SE3(self.poses), self.patches[:, :self.m], self.intrinsics, self.ix[:self.m])
            points = (points[...,1,1,:3] / points[...,1,1,3:]).reshape(-1, 3)
            self.pg.points_[:len(points)] = points[:]

    def __edges_forw(self):
        r=self.cfg.PATCH_LIFETIME
        t0 = self.M * max((self.n - r), 0)
        t1 = self.M * max((self.n - 1), 0)
        return flatmeshgrid(
            torch.arange(t0, t1, device="cuda"),
            torch.arange(self.n-1, self.n, device="cuda"), indexing='ij')

    def __edges_back(self):
        r=self.cfg.PATCH_LIFETIME
        t0 = self.M * max((self.n - 1), 0)
        t1 = self.M * max((self.n - 0), 0)
        return flatmeshgrid(torch.arange(t0, t1, device="cuda"),
            torch.arange(max(self.n-r, 0), self.n, device="cuda"), indexing='ij')
    
    def project_point(self, point):
        point_hom = np.append(point, 1)
        current_pose = self.get_current_pose()
        fx, fy, cx, cy = self.current_intrinsics
        cam_point = current_pose @ point_hom
        if cam_point[2] <= 0: 
            return None
        x = (cam_point[0]/cam_point[2]) * fx + cx
        y = (cam_point[1]/cam_point[2]) * fy + cy
        return (int(x), int(y))
    
    def _non_max_suppression(self, heatmap, kernel_size=5):
        if heatmap.dim() == 3:
            heatmap = heatmap.unsqueeze(0)
        
        pad = kernel_size // 2
        padding = (pad, pad, pad, pad)
        
        padded_heatmap = F.pad(heatmap, padding, mode='constant', value=0)
        
        max_pool = F.max_pool2d(padded_heatmap, kernel_size, stride=1, padding=0)
        
        if max_pool.shape != heatmap.shape:
            h_diff = max_pool.size(2) - heatmap.size(2)
            w_diff = max_pool.size(3) - heatmap.size(3)
            h_start = h_diff // 2
            w_start = w_diff // 2
            max_pool = max_pool[:, :, h_start:h_start+heatmap.size(2), w_start:w_start+heatmap.size(3)]
        
        return heatmap * (heatmap == max_pool).float()

    def __call__(self, tstamp, image, intrinsics):
        """ track new frame """
        PROFILE = getattr(self.cfg, 'PROFILE', False)

        if not hasattr(self, '_timer'):
            self._timer = GPUTimer()
        T = self._timer

        if PROFILE:
            if not hasattr(self, 'time_stats'):
                self.time_stats = {k: 0.0 for k in ['1_Network_Patchify', '2_Edge_Update', '3_ScoreNet', '4_ZBuffer_Lifespan', '5_Suppression_Map', '6_Sampling', '7_Network_Extract', '8_Backend_Update']}
                self.time_frames = 0

            start_edge      = torch.cuda.Event(enable_timing=True)
            end_edge        = torch.cuda.Event(enable_timing=True)
            start_edge_conf = torch.cuda.Event(enable_timing=True)
            end_edge_conf   = torch.cuda.Event(enable_timing=True)
            start_score     = torch.cuda.Event(enable_timing=True)
            end_score       = torch.cuda.Event(enable_timing=True)
            start_lifespan  = torch.cuda.Event(enable_timing=True)
            end_lifespan    = torch.cuda.Event(enable_timing=True)
            start_sample    = torch.cuda.Event(enable_timing=True)
            end_sample      = torch.cuda.Event(enable_timing=True)
            start_suppress  = torch.cuda.Event(enable_timing=True)
            end_suppress    = torch.cuda.Event(enable_timing=True)
            start_viz       = torch.cuda.Event(enable_timing=True)
            end_viz         = torch.cuda.Event(enable_timing=True)
            start_pending   = torch.cuda.Event(enable_timing=True)
            end_pending     = torch.cuda.Event(enable_timing=True)

        ran_edge_conf = False
        ran_score_net = False
        ran_lifespan = False
        ran_sample = False
        ran_suppress = False
        ran_viz = False
        ran_pending = False

        if self.cfg.CLASSIC_LOOP_CLOSURE:
            self.long_term_lc(image, self.n)

        if (self.n+1) >= self.N:
            raise Exception(f'The buffer size is too small. You can increase it using "--opts BUFFER_SIZE={self.N*2}"')

        if self.viewer is not None:
            self.viewer.update_image(image.contiguous())

        image_vis = image
        image = 2 * (image[None,None] / 255.0) - 0.5
        
        if PROFILE: start_edge.record()
        e1 = T.start('1_edge_extract')
        with autocast(enabled=self.cfg.MIXED_PRECISION):
            edge_pred, hidden_features_seq = self.network.patchify(image, centroid_sel_strat=self.cfg.CENTROID_PRED_EDGE)
        T.stop(e1)
        if PROFILE: end_edge.record()

        edge_prob = torch.sigmoid(edge_pred[:, -1, 0])  # [B, H_edge, W_edge]

        candidate_points = None
        LOCAL_MAP_WINDOW = 30
        if self.score_net is not None and self.n >= 0:
            start_idx = max(0, self.pg.m - LOCAL_MAP_WINDOW * self.M)
            current_points = self.pg.points_[start_idx:self.pg.m] 
            current_pose = self.get_current_pose()
            current_intrinsics = intrinsics 
            self.current_intrinsics = current_intrinsics


            if PROFILE: start_edge_conf.record()
            ran_edge_conf = True
            e2 = T.start('2_edge_confidence')
            _, projected_coords, valid_points, _ = self.update_edge_confidence(
                current_pose,
                current_intrinsics,
                edge_prob,
                current_points,
                self.pg.edge_confidence_[start_idx:self.pg.m],
                update_mode='compute_only',
                start_idx=start_idx
            )
            T.stop(e2)
            if PROFILE: end_edge_conf.record()

            self._pending_edge_update = {
                'edge_prob': edge_prob.detach(),
                'intrinsics': current_intrinsics,
            }

            time_end_map_update = time.time()

            current_conf = self.pg.edge_confidence_[start_idx:self.pg.m].unsqueeze(1)    # [M, 1]
            current_regional = self.pg.regional_factor_[start_idx:self.pg.m].unsqueeze(1) # [M, 1]

            if current_regional.numel() > 0 and current_regional.max() > 0:
                valid_reg = current_regional[current_regional > 0].float()
                if valid_reg.numel() > 0:
                    k = max(1, int(valid_reg.numel() * 0.05))  # 第 5% 大 = 第 N*0.05 小
                    regional_p95 = torch.kthvalue(valid_reg, valid_reg.numel() - k + 1).values
                else:
                    regional_p95 = current_regional.max()
                regional_p95 = regional_p95.clamp(min=1e-6)
                regional_norm = (current_regional / regional_p95).clamp(0, 1)

            else:
                regional_norm = torch.zeros_like(current_regional)
                
            all_point_attrs = torch.cat([current_conf, regional_norm], dim=1)           # [M, 2]

            all_point_coords = projected_coords.clone()  # [M, 2] 所有点的投影坐标
            
            visible_mask = valid_points  # [M] bool tensor
            
            hidden_feat = hidden_features_seq.squeeze(0).squeeze(0)  # [384, H, W]
            
            _, H_feat_hidden, W_feat_hidden = hidden_feat.shape
            scale_x = self.wd / W_feat_hidden
            scale_y = self.ht / H_feat_hidden
            
            all_point_coords[:, 0] /= scale_x
            all_point_coords[:, 1] /= scale_y
            all_point_coords[:, 0].clamp_(0, W_feat_hidden - 1)
            all_point_coords[:, 1].clamp_(0, H_feat_hidden - 1)
            all_coords_feat = all_point_coords 
            
            if PROFILE: start_score.record()
            ran_score_net = True    
            with torch.no_grad():
                with autocast(enabled=self.cfg.MIXED_PRECISION):
                    e3 = T.start('3_score_net')
                    candidate_heatmap = self.score_net(
                        hidden_feat.half(),
                        all_coords_feat,
                        all_point_attrs.half(),
                        visible_mask,
                        current_points.half()
                    )
                    T.stop(e3)
            if PROFILE: end_score.record()


            self.current_valid_points = valid_points
            camera_pos = current_pose[:3, 3].detach().to(device="cuda", dtype=torch.float32)

            if PROFILE: start_lifespan.record()
            ran_lifespan = True 

            filtered_valid_local = self.filter_occluded_points_zbuffer(
                valid_points, 
                current_points,     
                projected_coords,  
                current_pose,
                grid_size=8, 
                depth_ratio_threshold=1.15
            )
            
            e4 = T.start('4_lifespan')
            self.lifespan.update(camera_pos, filtered_valid_local, start_idx)

            self.lifespan.prune_old_points(start_idx)
            if hasattr(self.lifespan, "newly_assigned_global"):
                self.lifespan.newly_assigned_global = torch.empty(0, dtype=torch.long, device="cuda")
            self.update_co_visibility(filtered_valid_local, start_idx)
            T.stop(e4)

            if PROFILE: end_lifespan.record()

            if self.pg.m > 0 and filtered_valid_local.sum() > 0:

                if PROFILE: start_suppress.record() # <--- 新增起点
                ran_suppress = True     # <--- 新增标志

                e5 = T.start('5_suppression')

                T.stop(e5)
                
                if PROFILE: end_suppress.record()

            heatmap_lowres = candidate_heatmap          
            
            if PROFILE: start_sample.record()
            ran_sample = True 

            e6 = T.start('6_sampling')

            candidate_points = unified_sampling_infer_fast(
                heatmap=heatmap_lowres, 
                K=self.cfg.PATCHES_PER_FRAME,
                contrast_power=1.0,
                score_threshold=0.0001,
                suppress_radius=10.0,
                border_margin=1,
                fallback_mode='topk_relaxed'
            )
            T.stop(e6)

            if PROFILE: end_sample.record()

        e7 = T.start('7_patchify_extract')
        with autocast(enabled=self.cfg.MIXED_PRECISION):
            fmap, gmap, imap, patches, index, clr, keypoint_types, all_coords = \
                self.network.patchify(image,
                    patches_per_image=self.cfg.PATCHES_PER_FRAME,
                    centroid_sel_strat=self.cfg.CENTROID_SEL_EDGE,
                    return_color=True,
                    candidate_points=candidate_points
                )
        T.stop(e7)

        if PROFILE: start_viz.record()
        ran_viz = True 

        if PROFILE: end_viz.record()

        ### update state attributes ###
        self.tlist.append(tstamp)
        self.pg.tstamps_[self.n] = self.counter
        self.pg.intrinsics_[self.n] = intrinsics / self.RES

        self.edge_pred.append(edge_pred)

        # color info for visualization
        clr = (clr[0,:,[2,1,0]] + 0.5) * (255.0 / 2)
        self.pg.colors_[self.n] = clr.to(torch.uint8)

        self.pg.index_[self.n + 1] = self.n + 1
        self.pg.index_map_[self.n + 1] = self.m + self.M

        if self.n > 1:
            if self.cfg.MOTION_MODEL == 'DAMPED_LINEAR':
                P1 = SE3(self.pg.poses_[self.n-1])
                P2 = SE3(self.pg.poses_[self.n-2])

                # To deal with varying camera hz
                *_, a,b,c = [1]*3 + self.tlist
                fac = (c-b) / (b-a)

                xi = self.cfg.MOTION_DAMPING * fac * (P1 * P2.inv()).log()
                tvec_qvec = (SE3.exp(xi) * P1).data
                self.pg.poses_[self.n] = tvec_qvec
            else:
                tvec_qvec = self.poses[self.n-1]
                self.pg.poses_[self.n] = tvec_qvec

        # TODO better depth initialization
        patches[:,:,2] = torch.rand_like(patches[:,:,2,0,0,None,None])
        if self.is_initialized:
            s = torch.median(self.pg.patches_[self.n-3:self.n,:,2])
            patches[:,:,2] = s

        self.pg.patches_[self.n] = patches

        ### update network attributes ###匹配参数 36/46
        self.imap_[self.n % self.pmem] = imap.squeeze()
        self.gmap_[self.n % self.pmem] = gmap.squeeze()
        self.fmap1_[:, self.n % self.mem] = F.avg_pool2d(fmap[0], 1, 1)
        self.fmap2_[:, self.n % self.mem] = F.avg_pool2d(fmap[0], 4, 4)

        self.counter += 1        
        if self.n > 0 and not self.is_initialized:
            if self.motion_probe() < 2.0:
                self.pg.delta[self.counter - 1] = (self.counter - 2, Id[0])
                return

        self.n += 1
        self.m += self.M

        if self.cfg.LOOP_CLOSURE:
            if self.n - self.last_global_ba >= self.cfg.GLOBAL_OPT_FREQ:
                """ Add loop closure factors """
                lii, ljj = self.pg.edges_loop()
                if lii.numel() > 0:
                    self.last_global_ba = self.n
                    self.append_factors(lii, ljj)

        # Add forward and backward factors
        self.append_factors(*self.__edges_forw())
        self.append_factors(*self.__edges_back())

        if self.n == 8 and not self.is_initialized:
            self.is_initialized = True

            for itr in range(12):
                e8a = self._timer.start('8a_init_update')
                self.update()
                self._timer.stop(e8a)

                if hasattr(self, '_pending_edge_update') and self._pending_edge_update is not None:
                    p = self._pending_edge_update
                    local_start_idx = max(0, self.pg.m - LOCAL_MAP_WINDOW * self.M)
                    points_slice = self.pg.points_[local_start_idx:self.pg.m]
                    conf_slice = self.pg.edge_confidence_[local_start_idx:self.pg.m]

                    e8p = self._timer.start('8p_pending_init')
                    new_conf, _, _, _ = self.update_edge_confidence(
                        self.get_current_pose(),
                        p['intrinsics'],
                        p['edge_prob'],
                        points_slice,
                        conf_slice,
                        update_mode='full_update',
                        start_idx=local_start_idx
                    )
                    self._timer.stop(e8p)

                    self.pg.edge_confidence_[local_start_idx:self.pg.m] = new_conf
                    self._pending_edge_update = None

        elif self.is_initialized:
            e8b = self._timer.start('8b_update_BA')
            self.update()
            self._timer.stop(e8b)

            if hasattr(self, '_pending_edge_update') and self._pending_edge_update is not None:
                p = self._pending_edge_update
                local_start_idx = max(0, self.pg.m - LOCAL_MAP_WINDOW * self.M)
                points_slice = self.pg.points_[local_start_idx:self.pg.m]
                conf_slice = self.pg.edge_confidence_[local_start_idx:self.pg.m]

                e8p = self._timer.start('8p_pending')
                new_conf, _, _, _ = self.update_edge_confidence(
                    self.get_current_pose(),
                    p['intrinsics'],
                    p['edge_prob'],
                    points_slice,
                    conf_slice,
                    update_mode='full_update',
                    start_idx=local_start_idx
                )
                self._timer.stop(e8p)

                self.pg.edge_confidence_[local_start_idx:self.pg.m] = new_conf
                self._pending_edge_update = None

            e8c = self._timer.start('8c_keyframe')
            self.keyframe()
            self._timer.stop(e8c)

        if self.cfg.CLASSIC_LOOP_CLOSURE:
            e8d = self._timer.start('8d_classic_lc')
            self.long_term_lc.attempt_loop_closure(self.n)
            self.long_term_lc.lc_callback()
            self._timer.stop(e8d)

        if PROFILE:
            torch.cuda.synchronize()
            self.profiling_data['edge_extraction'].append(start_edge.elapsed_time(end_edge))
            self.profiling_data['edge_confidence'].append(
                start_edge_conf.elapsed_time(end_edge_conf) if ran_edge_conf else 0.0)
            self.profiling_data['score_net'].append(
                start_score.elapsed_time(end_score) if ran_score_net else 0.0)
            self.profiling_data['lifespan_update'].append(
                start_lifespan.elapsed_time(end_lifespan) if ran_lifespan else 0.0)
            self.profiling_data['sampling'].append(
                start_sample.elapsed_time(end_sample) if ran_sample else 0.0)
            self.profiling_data['suppression_map'].append(
                start_suppress.elapsed_time(end_suppress) if ran_suppress else 0.0)
            self.profiling_data['visualization'].append(
                start_viz.elapsed_time(end_viz) if ran_viz else 0.0)
            self.profiling_data['pending_update'].append(
                start_pending.elapsed_time(end_pending) if ran_pending else 0.0)