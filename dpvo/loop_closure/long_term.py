import os

import kornia as K
import kornia.feature as KF
import numpy as np
import pypose as pp
import torch
import torch.nn.functional as F
import torch.multiprocessing as mp
from einops import asnumpy, rearrange, repeat
from torch_scatter import scatter_max

from .. import fastba
from .. import projective_ops as pops
from ..lietorch import SE3
from .optim_utils import SE3_to_Sim3, make_pypose_Sim3, ransac_umeyama, run_DPVO_PGO
from .retrieval import ImageCache, RetrievalDBOW


# ========================================================================
# Patch Retrieval Adapter (Step B)
# Drop-in replacement for RetrievalDBOW, uses slam.patch_retr.bank
# (imap+gmap GeM descriptors) instead of dBoW2/ORB.
# ========================================================================
# ========================================================================
#  1:  PatchRetrievalAdapter 
#   -  detect_loop  bug (cur_slot+1 > safe_max_slot )
#   -  best  inlier  ( close_loop )
#   -  estimate_3d_pairs():  PatchGraph  frame-local 3D 
#      DISK / LightGlue / 
# ========================================================================
class PatchRetrievalAdapter:
    """
    DPVO-native long-range loop closure backend.

    Replaces both the DBoW retrieval AND the DISK+LightGlue 3D-point
    correspondence stage. Inputs to ransac_umeyama come directly from the
    96 BA-optimized (u, v, d) patches in each candidate keyframe.
    """

    def __init__(self, slam_ref, sim_thresh=0.65, min_inliers=10, min_kf_gap=50):
        self.slam = slam_ref
        self.sim_thresh = sim_thresh
        self.min_inliers = min_inliers
        self.min_kf_gap = min_kf_gap

        # Compatibility with RetrievalDBOW interface
        self.found = []
        self.confirmed_pairs = set()
        self.n_detected = 0

        # Cache of last successful detection's inlier correspondence,
        # consumed by estimate_3d_pairs(). Tuple:
        #   (cur_slot, cand_slot, inlier_q_idx, inlier_c_idx)
        self._last_inliers = None

        #  Consecutive-detection consensus (DPV-SLAM paper 3.3 trick).
        # Only confirm a loop if the same OLD frame is the top-1 retrieval
        # match for K consecutive query frames. Reduces false positives
        # from visually-similar-but-distinct locations (e.g., parallel
        # street segments in KITTI 00).
        self._consec_history = []  # list of (cur_counter, cand_counter)
        self._consec_required = int(getattr(slam_ref.cfg,
                                            'CLASSIC_PATCH_CONSEC', 3))

        self._diag_cnt = 0

    def __call__(self, img_np, n):
        pass

    def keyframe(self, k):
        pass

    # =====================================================================
    # detect_loop:  (Stage 1 GeM + Stage 2 Lowe)
    # =====================================================================
    def detect_loop(self, thresh=None, num_repeat=None):
        """Return (i_slot, j_slot) where i_slot < j_slot if loop, else None.

         Bug fix: previous version had `cur_slot + 1 > safe_max_slot`
        defense which always triggered because cur_counter is picked AT
        safe_max_slot. Now allows cur_slot == safe_max_slot.

         NEW: caches inlier (q_idx, c_idx) correspondence so close_loop
        can lift them to 3D without re-running stage 2.
        """
        slam = self.slam
        pr = getattr(slam, 'patch_retr', None)
        if pr is None or len(pr.bank) < 3:
            return None

        # Determine safe query slot. imcache stored range covers
        # [0, slam.n - REMOVAL_WINDOW - 1], so the query slot only needs
        # slot+1  stored upper. The original "-3" margin is preserved.
        removal_window = getattr(slam.cfg, 'REMOVAL_WINDOW', 22)
        safe_max_slot = slam.n - removal_window - 3
        if safe_max_slot < 2:
            return None

        target_counter = int(slam.pg.tstamps_[safe_max_slot])
        valid_counters = [c for c in pr.bank.keys() if c <= target_counter]
        if not valid_counters:
            return None
        cur_counter = max(valid_counters)
        cur_entry = pr.bank[cur_counter]
        cur_frame_desc = cur_entry['frame_desc']
        cur_patch_desc = cur_entry['patch_desc']

        if pr._frame_bank_dirty or pr._frame_bank_stack is None \
                or pr._frame_bank_stack.shape[0] != len(pr.bank):
            pr._rebuild_frame_bank_stack()
        if pr._frame_bank_stack is None:
            return None

        # ===== Stage 1: GeM cosine =====
        sims = F.cosine_similarity(
            cur_frame_desc.unsqueeze(0).float(),
            pr._frame_bank_stack.float(),
            dim=1,
        )
        counters = pr._frame_bank_counters

        old_enough = (counters < (cur_counter - self.min_kf_gap)) \
                     & (counters <= cur_counter)
        sims = torch.where(old_enough, sims, torch.full_like(sims, -1.0))

        K_ = min(5, sims.numel())
        top_sims, top_idx = sims.topk(K_)

        self._diag_cnt += 1
        log_now = (self._diag_cnt % 50 == 1)
        if log_now:
            top1 = top_sims[0].item() if K_ > 0 else -1.0
            n_pass = (top_sims >= self.sim_thresh).sum().item()
            print(f"[PatchRetrAdapter][diag #{self._diag_cnt:4d}] "
                  f"cur_counter={cur_counter} (slot {safe_max_slot}), "
                  f"bank={len(pr.bank)}, top1_sim={top1:.3f}, "
                  f"n_pass_thresh={n_pass}/{K_}")

        # ===== Stage 2: bidirectional + Lowe verification =====
        best_score = -1.0
        best_cand_counter = -1
        best_inlier_q = None
        best_inlier_c = None

        for k in range(K_):
            cand_sim = top_sims[k].item()
            if cand_sim < self.sim_thresh:
                break
            cand_counter = int(counters[top_idx[k]].item())
            pair = (min(cand_counter, cur_counter), max(cand_counter, cur_counter))
            if pair in self.confirmed_pairs:
                continue
            cand_entry = pr.bank[cand_counter]
            try:
                n_in, msim, q_idx, c_idx = pr._stage2_patch_verify(
                    cur_patch_desc, cand_entry['patch_desc'])
            except Exception as e:
                print(f"[PatchRetrAdapter] Stage 2 failed: {e}")
                continue
            if log_now:
                print(f"  [Stage2] cand={cand_counter} sim={cand_sim:.3f} "
                      f"n_in={n_in} (need>={self.min_inliers})")
            if n_in < self.min_inliers:
                continue
            score = cand_sim * n_in
            if score > best_score:
                best_score = score
                best_cand_counter = cand_counter
                best_inlier_q = q_idx
                best_inlier_c = c_idx

        if best_cand_counter < 0:
            return None
        
        # ===== Consecutive-detection consensus =====
        self._consec_history.append((cur_counter, best_cand_counter))
        if len(self._consec_history) > self._consec_required:
            self._consec_history.pop(0)

        if len(self._consec_history) < self._consec_required:
            return None

        # Check if the last K detections all agree on the same OLD frame
        # (within a small window  exact equality is too strict because
        # neighboring KFs can both be valid loops).
        recent_cands = [c for _, c in self._consec_history]
        cand_window = max(recent_cands) - min(recent_cands)
        if cand_window > 5:    # candidates spread > 5 KFs apart -> not consistent
            return None

        # ===== Convert counters -> slots =====
        tstamps = torch.as_tensor(slam.pg.tstamps_[:slam.n], device='cpu')
        cur_match = (tstamps == cur_counter).nonzero(as_tuple=False)
        cand_match = (tstamps == best_cand_counter).nonzero(as_tuple=False)
        if cur_match.numel() == 0 or cand_match.numel() == 0:
            return None
        cur_slot = int(cur_match[0, 0].item())
        cand_slot = int(cand_match[0, 0].item())

        #  FIXED defense: allow cur_slot == safe_max_slot. The old
        # `+1 > safe_max_slot` was off-by-one and rejected ~all detections.
        if cur_slot > safe_max_slot or cand_slot < 1 or cand_slot > safe_max_slot:
            return None

        i_slot, j_slot = sorted([cand_slot, cur_slot])
        if j_slot - i_slot < self.min_kf_gap // 2:
            return None

        # cur is newer (larger slot) -> j_slot. cand is older -> i_slot.
        # inlier_q_idx is on the query (cur=j) side.
        # inlier_c_idx is on the candidate (cand=i) side.
        self._last_inliers = (cur_slot, cand_slot,
                              best_inlier_q.detach().cpu(),
                              best_inlier_c.detach().cpu())

        self.n_detected += 1
        if self.n_detected % 5 == 1:
            print(f"[PatchRetrAdapter] loop detected #{self.n_detected}: "
                  f"slots ({i_slot}, {j_slot}), counters "
                  f"({best_cand_counter}, {cur_counter}), score={best_score:.2f}")
        return (i_slot, j_slot)

    # =====================================================================
    # estimate_3d_pairs: drop-in replacement for DISK+LightGlue+triangulation
    # =====================================================================
    @torch.no_grad()
    def estimate_3d_pairs(self, i_slot, j_slot):
        """Compute 3D point correspondences between i_slot and j_slot using
        BA-optimized patches in the PatchGraph. Returns:

            i_pts: [N, 3] tensor  3D points in frame i's local SE3 frame
            j_pts: [N, 3] tensor  3D points in frame j's local SE3 frame

        Both indexed by the cached stage-2 Lowe inliers (one-to-one).
        Returns (None, None) if cache is stale or invalid.
        """
        if self._last_inliers is None:
            return None, None
        cur_slot, cand_slot, q_idx, c_idx = self._last_inliers
        # i_slot is older = cand_slot, j_slot is newer = cur_slot
        if i_slot != cand_slot or j_slot != cur_slot:
            return None, None
        if q_idx.numel() == 0 or c_idx.numel() == 0:
            return None, None
        if q_idx.numel() != c_idx.numel():
            return None, None

        slam = self.slam
        M = slam.M
        device = slam.patches.device

        # === Lift patches to frame-local 3D using pops.iproj ===
        # patches are [1, N*M, 3, 3, 3], the (1,1) cell holds (u, v, d) in
        # feature-space coords. iproj gives homogeneous (X, Y, Z, W) with
        # W=d, so 3D = (X/W, Y/W, Z/W) = ((u-cx)/(fx*d), (v-cy)/(fy*d), 1/d).
        kk_i = i_slot * M + c_idx.to(device).long()
        kk_j = j_slot * M + q_idx.to(device).long()

        patches_i = slam.patches[:, kk_i]                      # [1, N, 3, 3, 3]
        patches_j = slam.patches[:, kk_j]
        intr_i = slam.intrinsics[:, [i_slot]].repeat(1, kk_i.numel(), 1)  # [1, N, 4]
        intr_j = slam.intrinsics[:, [j_slot]].repeat(1, kk_j.numel(), 1)

        homo_i = pops.iproj(patches_i, intr_i)                 # [1, N, 3, 3, 4]
        homo_j = pops.iproj(patches_j, intr_j)
        # Take center cell (1, 1) and normalize
        wi = homo_i[0, :, 1, 1, 3:].clamp(min=1e-6)
        wj = homo_j[0, :, 1, 1, 3:].clamp(min=1e-6)
        i_pts = homo_i[0, :, 1, 1, :3] / wi                    # [N, 3]
        j_pts = homo_j[0, :, 1, 1, :3] / wj

        # Filter degenerate points (NaN/Inf, non-positive depth, far points)
        # Depth = z = 1/d. Cap at 50m for KITTI (DPVS uses 20m for DISK).
        # DPVO patches use normalized inverse depth, NOT meters. The original
        # DEPTH_MAX=50 was tuned for DISK keypoints (real metric depth, where
        # 20m is "far point"). In DPVO's normalized space, the equivalent of
        # "far but trackable" is hard to fix as a constant  instead we filter
        # per-pair using a relative quantile (cap at 5x the per-frame median).
        mask = torch.isfinite(i_pts).all(dim=-1) & torch.isfinite(j_pts).all(dim=-1)
        mask &= (i_pts[:, 2] > 0) & (j_pts[:, 2] > 0)
        if mask.sum() >= 4:
            z_i = i_pts[mask, 2]
            z_j = j_pts[mask, 2]
            # 5x median is a generous "definitely too far" cap, vs hard 50
            cap_i = 5.0 * z_i.median()
            cap_j = 5.0 * z_j.median()
            full_mask = mask.clone()
            full_mask[mask] = (z_i < cap_i) & (z_j < cap_j)
            mask = full_mask
        i_pts = i_pts[mask]
        j_pts = j_pts[mask]
        return i_pts, j_pts

    def confirm_loop(self, i_slot, j_slot):
        slam = self.slam
        try:
            ci = int(slam.pg.tstamps_[i_slot])
            cj = int(slam.pg.tstamps_[j_slot])
            self.confirmed_pairs.add((min(ci, cj), max(ci, cj)))
        except Exception as e:
            print(f"[PatchRetrAdapter] confirm_loop failed: {e}")

    def save_up_to(self, n):
        pass

    def close(self):
        print(f"[PatchRetrAdapter] closed, total detected={self.n_detected}, "
              f"confirmed={len(self.confirmed_pairs)}")

# ========================================================================
# LongTermLoopClosure (lightly modified to support adapter)
# ========================================================================
# ========================================================================
#  2:  LongTermLoopClosure 
#   - __init__:  use_patch_retr  DISK / LightGlue 
#   - close_loop:  patch-only ,  estimate_3d_pairs()
#                  estimate_3d_keypoints + LightGlue 
# ========================================================================

# ----  LongTermLoopClosure.__init__  ----
class LongTermLoopClosure:

    def __init__(self, cfg, patchgraph, slam_ref=None):
        self.cfg = cfg

        # ===== Choose retrieval backend =====
        self.use_patch_retr = bool(getattr(cfg, 'CLASSIC_USE_PATCH_RETR', False))
        if self.use_patch_retr:
            if slam_ref is None:
                raise RuntimeError("CLASSIC_USE_PATCH_RETR=True requires slam_ref")
            self.retrieval = PatchRetrievalAdapter(
                slam_ref,
                sim_thresh=getattr(cfg, 'CLASSIC_PATCH_SIM_THRESH', 0.65),
                min_inliers=getattr(cfg, 'CLASSIC_PATCH_MIN_INLIERS', 10),
                min_kf_gap=getattr(cfg, 'CLASSIC_PATCH_MIN_KF_GAP', 50),
            )
            print("[LongTermLC] using PATCH-ONLY pipeline "
                  "(retrieval + 3D-pairs + Sim3, NO DBoW/DISK/LightGlue)")
        else:
            self.retrieval = RetrievalDBOW()
            print("[LongTermLC] using dBoW2/ORB retrieval (DPVO original)")

        self.imcache = ImageCache()

        # PGO process pool (unchanged  we still use run_DPVO_PGO)
        self.lc_pool = mp.Pool(processes=1)
        self.lc_process = self.lc_pool.apply_async(os.getpid)
        self.manager = mp.Manager()
        self.result_queue = self.manager.Queue()
        self.lc_in_progress = False

        self.pg = patchgraph
        self.loop_ii = torch.zeros(0, dtype=torch.long)
        self.loop_jj = torch.zeros(0, dtype=torch.long)

        self.lc_count = 0

        # warmup numba JIT
        ransac_umeyama(np.random.randn(3, 3), np.random.randn(3, 3),
                       iterations=200, threshold=0.01)

        #  Skip heavy DISK + LightGlue loads when running patch-only.
        # Saves ~600MB GPU mem and several seconds at startup.
        if self.use_patch_retr:
            self.detector = None
            self.matcher = None
        else:
            self.detector = KF.DISK.from_pretrained("depth").to("cuda").eval()
            self.matcher = KF.LightGlue("disk").to("cuda").eval()

    # =====  close_loop  =====
    def close_loop(self, i, j, n):
        """Estimate Sim3(i, j) from inlier 3D-3D correspondences and
        kick off Sim3 PGO. Two backends:

            (a) DBoW path:  DISK keypoints + LightGlue matching + 3-frame
                triangulation + ransac_umeyama       (DPVS original)
            (b) patch-only: estimate_3d_pairs()      (our method)

        Both feed identical (i_pts, j_pts) shape into ransac_umeyama.
        Sim3 PGO downstream is identical.
        """
        # ---- pick MIN_NUM_INLIERS based on backend ----
        if self.use_patch_retr:
            MIN_NUM_INLIERS = int(getattr(self.cfg, 'CLASSIC_PATCH_MIN_INLIERS', 8))
        else:
            MIN_NUM_INLIERS = 30

        # =====================================================================
        # Backend A  patch-only: skip DISK + LightGlue, use cached
        # stage-2 inlier correspondences from PatchRetrievalAdapter.
        # =====================================================================
        if self.use_patch_retr:
            i_pts, j_pts = self.retrieval.estimate_3d_pairs(i, j)
            if i_pts is None or j_pts is None:
                print(f"[LongTermLC] patch path: no cached inliers for ({i}, {j})")
                return False
            n_pts = i_pts.shape[0]
            if n_pts < MIN_NUM_INLIERS:
                print(f"[LongTermLC] patch path: only {n_pts} valid 3D-3D pairs "
                      f"after depth filter (need {MIN_NUM_INLIERS})")
                return False

            i_pts_np = asnumpy(i_pts.double())
            j_pts_np = asnumpy(j_pts.double())

            ransac_th = float(getattr(self.cfg, 'CLASSIC_PATCH_RANSAC_TH', 0.1))
            r, t, s, num_inliers = ransac_umeyama(
                i_pts_np, j_pts_np,
                iterations=400, threshold=ransac_th,
            )
            if r is not None:
                s = 1.0
            if r is None or num_inliers < MIN_NUM_INLIERS:
                print(f"[LongTermLC] patch path: umeyama inliers="
                      f"{num_inliers} < {MIN_NUM_INLIERS}, reject")
                return False

            print(f"[LongTermLC] patch path: ACCEPTED ({i}, {j}) "
                  f"with {num_inliers}/{n_pts} umeyama inliers, scale={s:.3f}")

        # =====================================================================
        # Backend B  DBoW original (unchanged from DPV-SLAM++)
        # =====================================================================
        else:
            try:
                i_pts, i_feat = self.estimate_3d_keypoints(i)
                j_pts, j_feat = self.estimate_3d_keypoints(j)
            except (AssertionError, RuntimeError, IndexError) as e:
                print(f"[LongTermLC] estimate_3d_keypoints failed for ({i}, {j}): {e}")
                return False
            _, _, iz = i_pts.mT
            _, _, jz = j_pts.mT
            th = 20
            i_pts = i_pts[iz < th]
            j_pts = j_pts[jz < th]
            for key in ['keypoints', 'descriptors']:
                i_feat[key] = i_feat[key][:, iz < th]
                j_feat[key] = j_feat[key][:, jz < th]

            if i_pts.numel() < MIN_NUM_INLIERS:
                return False

            n_kp_i = i_feat['keypoints'].shape[1]
            n_kp_j = j_feat['keypoints'].shape[1]
            if n_kp_i == 0 or n_kp_j == 0:
                return False

            try:
                out = self.matcher({"image0": i_feat, "image1": j_feat})
            except RuntimeError as e:
                print(f"[LongTermLC] LightGlue matcher failed for ({i}, {j}): {e}")
                return False

            matches = out["matches"][0]
            if matches.numel() == 0:
                return False
            i_ind, j_ind = matches.mT
            i_pts = i_pts[i_ind]
            j_pts = j_pts[j_ind]
            assert i_pts.shape == j_pts.shape, (i_pts.shape, j_pts.shape)
            i_pts, j_pts = asnumpy(i_pts.double()), asnumpy(j_pts.double())

            if i_pts.size < MIN_NUM_INLIERS:
                return False

            r, t, s, num_inliers = ransac_umeyama(
                i_pts, j_pts, iterations=400, threshold=0.1)

            if r is None or num_inliers < MIN_NUM_INLIERS:
                return False

        # =====================================================================
        # Common downstream: package Sim3 and dispatch to PGO process
        # =====================================================================
        far_rel_pose = make_pypose_Sim3(r, t, s)[None]
        Gi = pp.SE3(self.pg.poses[:, self.loop_ii])
        Gj = pp.SE3(self.pg.poses[:, self.loop_jj])
        Gij = Gj * Gi.Inv()
        prev_sim3 = SE3_to_Sim3(Gij).data[0].cpu()
        loop_poses = pp.Sim3(torch.cat((prev_sim3, far_rel_pose)))
        loop_ii = torch.cat((self.loop_ii, torch.tensor([i])))
        loop_jj = torch.cat((self.loop_jj, torch.tensor([j])))

        pred_poses = pp.SE3(self.pg.poses_[:n]).Inv().cpu()

        self.loop_ii = loop_ii
        self.loop_jj = loop_jj

        torch.set_num_threads(1)
        self.lc_in_progress = True
        self.lc_process = self.lc_pool.apply_async(
            run_DPVO_PGO,
            (pred_poses.data, loop_poses.data, loop_ii, loop_jj, self.result_queue))
        return True
    
    def detect_keypoints(self, images, num_features=2048):
        _, _, h, w = images.shape
        wh = torch.tensor([w, h]).view(1, 2).float().cuda()
        features = self.detector(images, num_features, pad_if_not_divisible=True,
                                 window_size=15, score_threshold=40.0)
        return [{
            "keypoints": f.keypoints[None],
            "descriptors": f.descriptors[None],
            "image_size": wh
        } for f in features]

    def __call__(self, img, n):
        img_np = K.tensor_to_image(img)
        self.retrieval(img_np, n)
        self.imcache(img_np, n)

    def keyframe(self, k):
        self.retrieval.keyframe(k)
        self.imcache.keyframe(k)

    def estimate_3d_keypoints(self, i):
        image_orig = self.imcache.load_frames([i - 1, i, i + 1], self.pg.intrinsics.device)
        image = image_orig.float() / 255
        fl = self.detect_keypoints(image)

        trajectories = torch.full((2048, 3), -1, device='cuda', dtype=torch.long)
        trajectories[:, 1] = torch.arange(2048)

        out = self.matcher({"image0": fl[0], "image1": fl[1]})
        i0, i1 = out["matches"][0].mT
        trajectories[i1, 0] = i0

        out = self.matcher({"image0": fl[2], "image1": fl[1]})
        i2, i1 = out["matches"][0].mT
        trajectories[i1, 2] = i2

        trajectories = trajectories[torch.randperm(2048)]
        trajectories = trajectories[trajectories.min(dim=1).values >= 0]

        a, b, c = trajectories.mT
        n, _ = trajectories.shape
        kps0 = fl[0]['keypoints'][:, a]
        kps1 = fl[1]['keypoints'][:, b]
        kps2 = fl[2]['keypoints'][:, c]

        desc1 = fl[1]['descriptors'][:, b]
        image_size = fl[1]["image_size"]

        kk = torch.arange(n).cuda().repeat(2)
        ii = torch.ones(2 * n, device='cuda', dtype=torch.long)
        jj = torch.zeros(2 * n, device='cuda', dtype=torch.long)
        jj[n:] = 2

        true_disp = self.pg.patches_[i, :, 2, 1, 1].median()
        patches = torch.cat((kps1, torch.ones(1, n, 1).cuda() * true_disp), dim=-1)
        patches = repeat(patches, '1 n uvd -> 1 n uvd 3 3', uvd=3)
        target = rearrange(torch.stack((kps0, kps2)), 'ot 1 n uv -> 1 (ot n) uv', uv=2, n=n, ot=2)
        weight = torch.ones_like(target)

        poses = self.pg.poses[:, i - 1:i + 2].clone()
        intrinsics = self.pg.intrinsics[:, i - 1:i + 2].clone() * 4

        coords = pops.transform(SE3(poses), patches, intrinsics, ii, jj, kk)
        coords = coords[:, :, 1, 1]

        lmbda = torch.as_tensor([1e-3], device="cuda")
        fastba.BA(poses, patches, intrinsics,
                  target, weight, lmbda, ii, jj, kk, 3, 3, M=-1, iterations=6, eff_impl=False)

        coords = pops.transform(SE3(poses), patches, intrinsics, ii, jj, kk)
        coords = coords[:, :, 1, 1]
        residual = (coords - target).norm(dim=-1).squeeze(0)
        assert residual.numel() == 2 * n
        mask = scatter_max(residual, kk)[0] < 2

        points = pops.iproj(patches, intrinsics[:, torch.ones(n, device='cuda', dtype=torch.long)])
        points = (points[..., 1, 1, :3] / points[..., 1, 1, 3:])

        return points[:, mask].squeeze(0), {
            "keypoints": kps1[:, mask], "descriptors": desc1[:, mask], "image_size": image_size}

    def attempt_loop_closure(self, n):
        if self.lc_in_progress:
            return

        cands = self.retrieval.detect_loop(
            thresh=self.cfg.LOOP_RETR_THRESH,
            num_repeat=self.cfg.LOOP_CLOSE_WINDOW_SIZE)
        if cands is not None:
            i, j = cands
            lc_result = self.close_loop(i, j, n)
            self.lc_count += int(lc_result)
            if lc_result:
                self.retrieval.confirm_loop(i, j)
            self.retrieval.found.clear()

        self.retrieval.save_up_to(n - self.cfg.REMOVAL_WINDOW - 2)
        self.imcache.save_up_to(n - self.cfg.REMOVAL_WINDOW - 1)

    def terminate(self, n):
        self.retrieval.save_up_to(n - 1)
        self.imcache.save_up_to(n - 1)
        self.attempt_loop_closure(n)
        if self.lc_in_progress:
            self.lc_callback(skip_if_empty=False)
        self.lc_process.get()
        self.imcache.close()
        self.lc_pool.close()
        self.retrieval.close()
        print(f"LC COUNT: {self.lc_count}")

    def _rescale_deltas(self, s):
        tstamp_2_rescale = {}
        for i in range(self.pg.n):
            tstamp_2_rescale[self.pg.tstamps_[i]] = s[i]

        for t, (t0, dP) in self.pg.delta.items():
            t_src = t
            while t_src in self.pg.delta:
                t_src, _ = self.pg.delta[t_src]
            s1 = tstamp_2_rescale[t_src]
            self.pg.delta[t] = (t0, dP.scale(s1))

    def lc_callback(self, skip_if_empty=True):
        if skip_if_empty and self.result_queue.empty():
            return
        self.lc_in_progress = False
        final_est = self.result_queue.get()
        safe_i, _ = final_est.shape
        res, s = final_est.tensor().cuda().split([7, 1], dim=1)
        s1 = torch.ones(self.pg.n, device=s.device)
        s1[:safe_i] = s.squeeze()

        self.pg.poses_[:safe_i] = SE3(res).inv().data
        self.pg.patches_[:safe_i, :, 2] /= s.view(safe_i, 1, 1, 1)
        self._rescale_deltas(s1)
        self.pg.normalize()
