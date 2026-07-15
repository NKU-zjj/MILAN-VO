"""
unified_sampling 的推理加速版本 (unified_sampling_fast.py)
==========================================================
作用域：仅替换 unified_sampling(mode='infer', ...) 的推理路径。
        训练路径完全不动，继续用原版 unified_sampling(mode='train')，
        以保留 soft-centroid 的可微梯度。

加速思路（模仿 dpvo.py 顶部的 _greedy_nms_fixed_radius / _greedy_nms_adaptive）：
  1. GPU 上一次性算 prob (sigmoid → ** → 边界清零)
  2. 单次 GPU sort + 单次 D2H 传输
     ★ 替换原版 96 次 .item() 同步（约 30ms → < 0.5ms）
  3. Numba JIT 跑两阶段贪心 NMS（首帧编译 ~1s，cache=True 后续 < 10ms 加载）

精度保证 —— 严格等价于原 unified_sampling(mode='infer', ...)：
  ✓ 概率变换路径字节级一致：
      looks_like_prob 自检 → sigmoid → clamp(min=1e-8) → ** contrast_power
  ✓ 主循环 hard NMS 等价：
      候选池 = 按 prob 降序、在 border 内、prob > score_threshold 的所有像素
      硬抑制半径 = suppress_radius（与原版 suppress[dist_sq < suppress_radius**2]=1.0 一致）
      "提前退出" 等价于扫完该候选池
  ✓ topk_relaxed fallback 等价：
      候选池扩展到 border 内 prob > 0 的全部像素
      继续贪心 NMS，新点自动避开主循环已选点（同一选中数组）
  ✓ topk_strict / hybrid_uniform / uniform_in_border / random 完全照搬原版语义
  ✓ 极端兜底完全复用 unified_sampling 原文件中的 _uniform_in_border_with_distance
  ✓ 输出 dtype = float32、最终 clamp 行为、坐标顺序与原版一致

只服务于 mode='infer'。如果 numba 不可用，自动 fallback 到原 unified_sampling，
不会有正确性问题，只是失去加速。
"""

import numpy as np
import torch


# ============================================================
#  Numba JIT 内核
# ============================================================
try:
    from numba import njit

    @njit(cache=True, fastmath=True)
    def _us_greedy_nms_two_stage(x_arr, y_arr,
                                 stage1_count, stage2_count,
                                 num_samples, radius_sq):
        """
        两阶段固定半径贪心 NMS（严格等价于 unified_sampling 主循环 + topk_relaxed）。

        输入:
          x_arr, y_arr      : 全部候选点的 (x, y) 坐标，已按 score 降序排列
          stage1_count      : 主循环候选池大小 = (prob > score_threshold).sum()
                              对应原版 base_valid 区域
          stage2_count      : 总候选池大小 = (prob > 0).sum() （仅 topk_relaxed 模式 > stage1_count）
                              对应原版 fallback 的 work_fb > 1e-8 的像素
                              如果不是 topk_relaxed，传入 stage1_count 即可
          num_samples       : 目标点数 K
          radius_sq         : suppress_radius ** 2

        返回:
          sel_id : 被选中点在 x_arr/y_arr 中的索引
          n_sel  : 总选点数
          n_main : stage 1 选了多少个（仅供调试 / verbose 用）
        """
        sel_x  = np.empty(num_samples, dtype=np.float32)
        sel_y  = np.empty(num_samples, dtype=np.float32)
        sel_id = np.empty(num_samples, dtype=np.int64)
        n_sel  = 0

        # ── Stage 1: 主循环 (= 原版 base_valid 内的贪心 NMS) ──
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

        n_main = n_sel  # 主循环结束时已选点数（与原版 len(all_points) 一致）

        # ── Stage 2: topk_relaxed fallback（仅 stage2_count > stage1_count 才进入）──
        # 候选池扩展到 border 内的所有 prob > 0 像素，
        # 新点会自动被 sel_x / sel_y 排除（即避开主循环已选点的抑制区）。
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
    # print("[unified_sampling_fast] Numba JIT ready (warm-up ~1s on first call)")

except ImportError:
    _US_NUMBA_OK = False
    print("[unified_sampling_fast] Numba 未安装 → 自动回退到原 unified_sampling")


# ============================================================
#  延迟导入原版函数（避免循环 import）
# ============================================================
def _import_original_unified_sampling():
    from .unified_sampling import unified_sampling
    return unified_sampling


def _import_uniform_in_border():
    from .unified_sampling import _uniform_in_border_with_distance
    return _uniform_in_border_with_distance


# ============================================================
#  主函数
# ============================================================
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
    # ── 兼容参数（infer 路径不用，但保留签名一致以方便切换）──
    temperature=0.5,
    local_window=6,
    verbose=False,
):
    """
    严格等价于 unified_sampling(heatmap, K=K, mode='infer', ...) 的加速版。
    参数含义与原版完全一致，请直接看 unified_sampling 的 docstring。
    """
    # ── 0. Numba 不可用 → 回退原版 ──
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

    # ── 1. 形状 / dtype 与原版一致 ──
    device = heatmap.device
    OUTPUT_DTYPE = torch.float32
    if heatmap.dim() == 3:
        heatmap = heatmap[0]
    H, W = heatmap.shape

    # ── 2. 概率变换（与原版字节级一致）──
    # ★ 自检：输入是否已是 [0,1] 概率。原版用了 2 次 .item()，这里合并成 1 次 D2H。
    h_float = heatmap.float()
    minmax  = torch.stack([h_float.min(), h_float.max()]).cpu()
    hmin, hmax = minmax[0].item(), minmax[1].item()
    looks_like_prob = (hmin >= -1e-4) and (hmax <= 1.0 + 1e-4)

    if looks_like_prob:
        prob_hd = h_float.clamp(min=1e-8)
    else:
        prob_hd = torch.sigmoid(h_float).clamp(min=1e-8)

    prob = prob_hd ** contrast_power

    # ── 3. border 解析（与原版一致）──
    if border_margin_tblr is not None:
        mt, mb, ml, mr = border_margin_tblr
    else:
        mt = mb = ml = mr = border_margin

    # ── 4. threshold 处理（绝对 / 分位数，与原版一致）──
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

    # ── 5. 构造排序候选池 ──
    # 把 border 区的 prob 设 0，使其在降序排序后落到末尾，被 stage2_count 自然截断。
    # 这样 stage1 / stage2 都自动遵守 border 限制（语义 ⇔ 原版 base_valid[border] = False）。
    prob_for_sort = prob.clone()
    if mt > 0:  prob_for_sort[:mt, :]  = 0.0
    if mb > 0:  prob_for_sort[-mb:, :] = 0.0
    if ml > 0:  prob_for_sort[:, :ml]  = 0.0
    if mr > 0:  prob_for_sort[:, -mr:] = 0.0

    # ── 6. GPU 单次 sort + 单次 D2H ──
    scores_flat = prob_for_sort.flatten()
    sorted_scores_gpu, sorted_idx_gpu = torch.sort(scores_flat, descending=True)

    # 一次性把所有需要的数据传到 CPU，后续 numba 都在 CPU 跑
    sorted_scores_np = sorted_scores_gpu.cpu().numpy().astype(np.float32)
    sorted_idx_np    = sorted_idx_gpu.cpu().numpy().astype(np.int64)

    x_np = (sorted_idx_np %  W).astype(np.float32)
    y_np = (sorted_idx_np // W).astype(np.float32)

    # stage1_count = base_valid 像素数（与原版 base_valid.sum() 一致）
    stage1_count = int((sorted_scores_np > actual_threshold).sum())
    # stage2_count = border 内 prob > 0 的像素数（topk_relaxed 候选池上限）
    stage2_count = int((sorted_scores_np > 0.0).sum())

    if verbose:
        ratio = 100.0 * stage1_count / max(1, H * W)
        print(f"[unified_sampling_fast] base_valid={stage1_count}/{H*W} ({ratio:.1f}%, "
              f"threshold={actual_threshold:.4f}, border T/B/L/R={mt}/{mb}/{ml}/{mr})")

    # ── 7. hybrid_uniform 的"塌缩切换"逻辑（与原版一致）──
    effective_fallback = fallback_mode
    if fallback_mode == 'hybrid_uniform':
        min_healthy = int(K * 2)
        if stage1_count < min_healthy:
            effective_fallback = 'uniform_in_border'   # 触发保险
            if verbose:
                print(f"[unified_sampling_fast] ⚠️ 热图塌缩 "
                      f"(valid={stage1_count} < {min_healthy})，切换 uniform_in_border")
        else:
            effective_fallback = 'topk_strict'

    # ── 8. 决定 stage 2 候选池范围 ──
    # 只有 topk_relaxed 才扩展到 stage2_count；其余模式 stage2 不接力，
    # 不足部分让下游 step 11 / 12 处理（与原版 _fallback_sample 行为一致）。
    if effective_fallback == 'topk_relaxed':
        stage2_for_numba = stage2_count
    else:
        stage2_for_numba = stage1_count   # 等价于 numba 不进入 stage 2

    # ── 9. Numba 贪心 NMS（一次调用搞定主循环 + topk_relaxed fallback）──
    radius_sq = float(suppress_radius * suppress_radius)
    sel_id, n_sel, n_main = _us_greedy_nms_two_stage(
        x_np, y_np,
        int(stage1_count), int(stage2_for_numba),
        int(K), radius_sq,
    )
    n_sel  = int(n_sel)
    n_main = int(n_main)

    if verbose:
        print(f"[unified_sampling_fast] numba 选了 {n_sel}/{K} "
              f"(主循环 {n_main}, fallback {n_sel - n_main})")

    # ── 10. 把选中的坐标写回 GPU（gather 一次，避免逐点 host→device 拷贝）──
    coords = torch.zeros(K, 2, device=device, dtype=OUTPUT_DTYPE)
    if n_sel > 0:
        sel_id_t     = torch.from_numpy(sel_id[:n_sel]).to(device)
        sel_flat_idx = sorted_idx_gpu[sel_id_t]            # GPU 上 gather
        coords[:n_sel, 0] = (sel_flat_idx %  W).float()
        coords[:n_sel, 1] = (sel_flat_idx // W).float()
    n_filled = n_sel

    # ── 11. 不足 K 点 → 按 fallback_mode 接力 ──
    # 对应原版 step 4 fallback 之外的"最终兜底"路径。
    if n_filled < K:
        needed = K - n_filled

        if effective_fallback == 'random':
            # 原版 _fallback_sample('random'): 全图随机（无距离检查）。
            # 直接批量生成，避开 .item() 同步。
            x_lo, x_hi = ml, max(ml, W - mr - 1)
            y_lo, y_hi = mt, max(mt, H - mb - 1)
            rand_x = torch.randint(x_lo, x_hi + 1, (needed,), device=device).float()
            rand_y = torch.randint(y_lo, y_hi + 1, (needed,), device=device).float()
            coords[n_filled:n_filled + needed, 0] = rand_x
            coords[n_filled:n_filled + needed, 1] = rand_y
            n_filled += needed
        else:
            # 其他模式（topk_strict / topk_relaxed / uniform_in_border / hybrid_uniform）
            # 都接力到原版的 _uniform_in_border_with_distance（带距离排斥）。
            # 这部分调用频率极低（主路径几乎填满 K），所以不必加速。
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

    # ── 12. 极端兜底（与原版 step 5 一致；几乎不会进）──
    while n_filled < K:
        x_lo, x_hi = ml, W - mr - 1
        y_lo, y_hi = mt, H - mb - 1
        px = torch.randint(x_lo, x_hi + 1, (1,), device=device).item()
        py = torch.randint(y_lo, y_hi + 1, (1,), device=device).item()
        coords[n_filled, 0] = float(px)
        coords[n_filled, 1] = float(py)
        n_filled += 1

    # ── 13. 最终 clamp（与原版完全一致）──
    coords = torch.stack([
        coords[:, 0].clamp(ml, W - mr - 1),
        coords[:, 1].clamp(mt, H - mb - 1),
    ], dim=-1)

    return coords