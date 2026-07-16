import numpy as np
import torch

try:
    from numba import njit

    @njit(cache=True, fastmath=True)
    def _us_greedy_nms_two_stage(x_arr, y_arr,
                                 stage1_count, stage2_count,
                                 num_samples, radius_sq):
        sel_x  = np.empty(num_samples, dtype=np.float32)
        sel_y  = np.empty(num_samples, dtype=np.float32)
        sel_id = np.empty(num_samples, dtype=np.int64)
        n_sel  = 0

        for i in range(stage1_count):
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

        n_main = n_sel 

        if n_sel < num_samples and stage2_count > stage1_count:
            for i in range(stage1_count, stage2_count):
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

        return sel_id[:n_sel], n_sel, n_main

    _US_NUMBA_OK = True

except ImportError:
    _US_NUMBA_OK = False
    print("[unified_sampling_fast] Numba not available, falling back to original unified_sampling (slower).")

def _import_original_unified_sampling():
    from .unified_sampling import unified_sampling
    return unified_sampling

def _import_uniform_in_border():
    from .unified_sampling import _uniform_in_border_with_distance
    return _uniform_in_border_with_distance

def unified_sampling_infer_fast(
    heatmap,
    K=96,
    contrast_power=2.0,
    score_threshold=0.05,
    threshold_mode='absolute',
    suppress_radius=8.0,
    border_margin=2,
    border_margin_tblr=None,
    fallback_mode='topk_strict',
    hybrid_valid_ratio=0.05,
    temperature=0.5,
    local_window=6,
    verbose=False,
):
    
    if not _US_NUMBA_OK:
        unified_sampling = _import_original_unified_sampling()
        return unified_sampling(
            heatmap, K=K, mode='infer',
            contrast_power=contrast_power,
            score_threshold=score_threshold,
            threshold_mode=threshold_mode,
            suppress_radius=suppress_radius,
            border_margin=border_margin,
            border_margin_tblr=border_margin_tblr,
            fallback_mode=fallback_mode,
            hybrid_valid_ratio=hybrid_valid_ratio,
            temperature=temperature,
            local_window=local_window,
            verbose=verbose,
        )

    device = heatmap.device
    OUTPUT_DTYPE = torch.float32
    if heatmap.dim() == 3:
        heatmap = heatmap[0]
    H, W = heatmap.shape

    h_float = heatmap.float()
    minmax  = torch.stack([h_float.min(), h_float.max()]).cpu()
    hmin, hmax = minmax[0].item(), minmax[1].item()
    looks_like_prob = (hmin >= -1e-4) and (hmax <= 1.0 + 1e-4)

    if looks_like_prob:
        prob_hd = h_float.clamp(min=1e-8)
    else:
        prob_hd = torch.sigmoid(h_float).clamp(min=1e-8)

    prob = prob_hd ** contrast_power

    if border_margin_tblr is not None:
        mt, mb, ml, mr = border_margin_tblr
    else:
        mt = mb = ml = mr = border_margin

    if threshold_mode == 'quantile':
        with torch.no_grad():
            interior = prob.clone()
            if mt > 0:  interior[:mt, :]  = 0.0
            if mb > 0:  interior[-mb:, :] = 0.0
            if ml > 0:  interior[:, :ml]  = 0.0
            if mr > 0:  interior[:, -mr:] = 0.0
            cutoff = torch.quantile(
                interior.flatten(),
                max(0.0, min(0.999, 1.0 - score_threshold))
            )
        actual_threshold = cutoff.item()
    else:
        actual_threshold = float(score_threshold)

    prob_for_sort = prob.clone()
    if mt > 0:  prob_for_sort[:mt, :]  = 0.0
    if mb > 0:  prob_for_sort[-mb:, :] = 0.0
    if ml > 0:  prob_for_sort[:, :ml]  = 0.0
    if mr > 0:  prob_for_sort[:, -mr:] = 0.0

    scores_flat = prob_for_sort.flatten()
    sorted_scores_gpu, sorted_idx_gpu = torch.sort(scores_flat, descending=True)

    sorted_scores_np = sorted_scores_gpu.cpu().numpy().astype(np.float32)
    sorted_idx_np    = sorted_idx_gpu.cpu().numpy().astype(np.int64)

    x_np = (sorted_idx_np %  W).astype(np.float32)
    y_np = (sorted_idx_np // W).astype(np.float32)

    stage1_count = int((sorted_scores_np > actual_threshold).sum())
    stage2_count = int((sorted_scores_np > 0.0).sum())

    if verbose:
        ratio = 100.0 * stage1_count / max(1, H * W)
        print(f"[unified_sampling_fast] base_valid={stage1_count}/{H*W} ({ratio:.1f}%, "
              f"threshold={actual_threshold:.4f}, border T/B/L/R={mt}/{mb}/{ml}/{mr})")

    effective_fallback = fallback_mode
    if fallback_mode == 'hybrid_uniform':
        min_healthy = int(K * 2)
        if stage1_count < min_healthy:
            effective_fallback = 'uniform_in_border'  
            if verbose:
                print(f"[unified_sampling_fast]"
                      f"(valid={stage1_count} < {min_healthy}), switch uniform_in_border")
        else:
            effective_fallback = 'topk_strict'

    if effective_fallback == 'topk_relaxed':
        stage2_for_numba = stage2_count
    else:
        stage2_for_numba = stage1_count   

    radius_sq = float(suppress_radius * suppress_radius)
    sel_id, n_sel, n_main = _us_greedy_nms_two_stage(
        x_np, y_np,
        int(stage1_count), int(stage2_for_numba),
        int(K), radius_sq,
    )
    n_sel  = int(n_sel)
    n_main = int(n_main)

    coords = torch.zeros(K, 2, device=device, dtype=OUTPUT_DTYPE)
    if n_sel > 0:
        sel_id_t     = torch.from_numpy(sel_id[:n_sel]).to(device)
        sel_flat_idx = sorted_idx_gpu[sel_id_t]            # GPU
        coords[:n_sel, 0] = (sel_flat_idx %  W).float()
        coords[:n_sel, 1] = (sel_flat_idx // W).float()
    n_filled = n_sel

    if n_filled < K:
        needed = K - n_filled

        if effective_fallback == 'random':
            x_lo, x_hi = ml, max(ml, W - mr - 1)
            y_lo, y_hi = mt, max(mt, H - mb - 1)
            rand_x = torch.randint(x_lo, x_hi + 1, (needed,), device=device).float()
            rand_y = torch.randint(y_lo, y_hi + 1, (needed,), device=device).float()
            coords[n_filled:n_filled + needed, 0] = rand_x
            coords[n_filled:n_filled + needed, 1] = rand_y
            n_filled += needed
        else:
            _uniform_in_border = _import_uniform_in_border()
            existing = [coords[i].clone() for i in range(n_filled)]
            extra = _uniform_in_border(
                num_needed=needed, H=H, W=W,
                mt=mt, mb=mb, ml=ml, mr=mr,
                suppress_radius=suppress_radius,
                existing_points=existing,
                device=device, mode='infer', heatmap_for_grad=None,
            )
            for pt in extra:
                if n_filled >= K:
                    break
                coords[n_filled] = pt
                n_filled += 1

    while n_filled < K:
        x_lo, x_hi = ml, W - mr - 1
        y_lo, y_hi = mt, H - mb - 1
        px = torch.randint(x_lo, x_hi + 1, (1,), device=device).item()
        py = torch.randint(y_lo, y_hi + 1, (1,), device=device).item()
        coords[n_filled, 0] = float(px)
        coords[n_filled, 1] = float(py)
        n_filled += 1

    coords = torch.stack([
        coords[:, 0].clamp(ml, W - mr - 1),
        coords[:, 1].clamp(mt, H - mb - 1),
    ], dim=-1)

    return coords