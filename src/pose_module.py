#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
import numpy as np
from typing import List, Tuple, Dict, Any

def safe_mean(values: List[float]) -> float:
    vals = [v for v in values if np.isfinite(v)]
    return float(np.mean(vals)) if vals else float('nan')


import numpy as np
from typing import Tuple


import numpy as np
from typing import Tuple

def safe_mean(seq):
    seq = [v for v in seq if np.isfinite(v)]
    return float(np.mean(seq)) if len(seq) > 0 else np.nan


import numpy as np
import math
from typing import Tuple

def safe_mean(seq):
    seq = [v for v in seq if np.isfinite(v)]
    return float(np.mean(seq)) if len(seq) > 0 else np.nan


def posture_from_keypoints(
    frame: np.ndarray,
    head_group: Tuple[int, ...] = (0, 1, 2, 3, 4),
    shoulder_idxs: Tuple[int, ...] = (5, 6),
    hip_idxs: Tuple[int, ...] = (11, 12),
    knee_idxs: Tuple[int, ...] = (13, 14),
    ankle_idxs: Tuple[int, ...] = (15, 16),
    lying_tilt_deg: float = 60.0,
    side_lying_ratio: float = 0.9,
    sitting_hip_knee_ratio: float = 0.18,
    collinear_ratio: float = 0.22,
    conf_thresh: float = 0.3,
    spatial_sigma: float = 2.8,
    noise_ratio_thresh: float = 0.5,
    return_debug: bool = False
):
    import math

    n = frame.shape[0]
    assert frame.ndim == 2 and frame.shape[1] >= 2, "frame must be [N, >=2]"
    conf = frame[:, 2] if frame.shape[1] >= 3 else np.ones(n, dtype=np.float32)

    def safe_mean(seq):
        seq = [v for v in seq if np.isfinite(v)]
        return float(np.mean(seq)) if len(seq) > 0 else math.nan

    # -------------------------
    # 组内空间一致性滤波
    # -------------------------
    def group_spatial_filter(idxs):
        xs, ys, valid_idxs = [], [], []
        for i in idxs:
            if (0 <= i < n and conf[i] >= conf_thresh and
                np.isfinite(frame[i, 0]) and np.isfinite(frame[i, 1])):
                xs.append(frame[i, 0]); ys.append(frame[i, 1]); valid_idxs.append(i)

        if len(valid_idxs) == 0:
            return np.array([False] * len(idxs), 1.0)

        mx = np.median(xs); my = np.median(ys)
        dx = np.abs(np.array(xs) - mx)
        dy = np.abs(np.array(ys) - my)
        mad_x = np.median(dx)
        mad_y = np.median(dy)
        scale_x = 1.4826 * (mad_x if mad_x > 0 else 1.0)
        scale_y = 1.4826 * (mad_y if mad_y > 0 else 1.0)

        zx = dx / scale_x
        zy = dy / scale_y

        keep_map = {}
        for i, zxi, zyi in zip(valid_idxs, zx, zy):
            keep_map[i] = (zxi <= spatial_sigma) and (zyi <= spatial_sigma)

        mask = [keep_map.get(i, False) for i in idxs]
        noise_ratio = 1.0 - (sum(mask) / len(valid_idxs))
        return np.array(mask, dtype=bool), noise_ratio

    # -------------------------
    # 噪音比例检测
    # -------------------------
    groups = [head_group, shoulder_idxs, hip_idxs, knee_idxs, ankle_idxs]
    group_names = ["head", "shoulder", "hip", "knee", "ankle"]
    noise_info = {}

    for name, g in zip(group_names, groups):
        _, noise_ratio = group_spatial_filter(g)
        noise_info[name] = noise_ratio
        if noise_ratio > noise_ratio_thresh:
            if return_debug:
                return "unknown", {"visible_ratio": 0.0, "reason": f"{name} noise ratio high", "noise_info": noise_info}
            return "unknown", 0.0

    # -------------------------
    # 平均坐标
    # -------------------------
    def avg_y(idxs):
        mask, _ = group_spatial_filter(idxs)
        ys = [frame[i, 1] for j, i in enumerate(idxs)
              if mask[j] and 0 <= i < n and conf[i] >= conf_thresh and np.isfinite(frame[i, 1])]
        return safe_mean(ys)

    def avg_xy(idxs):
        mask, _ = group_spatial_filter(idxs)
        xs = [frame[i, 0] for j, i in enumerate(idxs)
              if mask[j] and 0 <= i < n and conf[i] >= conf_thresh and np.isfinite(frame[i, 0])]
        ys = [frame[i, 1] for j, i in enumerate(idxs)
              if mask[j] and 0 <= i < n and conf[i] >= conf_thresh and np.isfinite(frame[i, 1])]
        return (safe_mean(xs), safe_mean(ys))

    head_y = avg_y(head_group)
    sh_x, sh_y = avg_xy(shoulder_idxs)
    hip_x, hip_y = avg_xy(hip_idxs)
    knee_x, knee_y = avg_xy(knee_idxs)
    ankle_y = avg_y(ankle_idxs)

    vis_list = [head_y, sh_y, hip_y, knee_y, ankle_y]
    visible_cnt = sum([0 if math.isnan(v) else 1 for v in vis_list])
    visible_ratio = visible_cnt / 5.0

    # -------------------------
    # ✅ 关键点异常检测逻辑
    # 如果踝点比头点更靠上（y值更小），且差距明显，判定异常
    # -------------------------
    if not math.isnan(head_y) and not math.isnan(ankle_y):
        if ankle_y < head_y - 35:  # 阈值可调，50像素表示明显反常
            if return_debug:
                return "unknown", {
                    "reason": f"ankle_y({ankle_y}) < head_y({head_y}) -> 异常",
                    "visible_ratio": 0.0,
                    "noise_info": noise_info
                }
            return "unknown", 0.0

    # -------------------------
    # 姿态规则判定
    # -------------------------
    body_h = abs(ankle_y - head_y) if not math.isnan(ankle_y) and not math.isnan(head_y) else abs(hip_y - sh_y)
    body_h = body_h if body_h > 1e-3 else 1.0

    dx = hip_x - sh_x
    dy = hip_y - sh_y
    trunk_tilt_deg = math.degrees(math.atan2(abs(dx), abs(dy) + 1e-6))

    ys_to_check = [v for v in [sh_y, hip_y, knee_y] if not math.isnan(v)]
    flat_ok = False
    if len(ys_to_check) >= 2:
        y_span = max(ys_to_check) - min(ys_to_check)
        flat_ok = (y_span / body_h <= collinear_ratio)

    hip_knee_dy_ratio = None
    if not math.isnan(knee_y):
        hip_knee_dy_ratio = (knee_y - hip_y) / body_h

    xs_to_check = [v for v in [sh_x, hip_x, knee_x] if not math.isnan(v)]
    x_span_ratio = None
    if len(xs_to_check) >= 2:
        x_span_ratio = (max(xs_to_check) - min(xs_to_check)) / body_h

    if trunk_tilt_deg >= lying_tilt_deg and flat_ok:
        result = 'lying'
    elif x_span_ratio is not None and x_span_ratio >= side_lying_ratio:
        result = 'lying'
    elif hip_knee_dy_ratio is not None and hip_knee_dy_ratio <= sitting_hip_knee_ratio and trunk_tilt_deg < lying_tilt_deg:
        result = 'sitting'
    elif trunk_tilt_deg < lying_tilt_deg:
        result = 'standing'
    else:
        result = 'unknown'

    confidence = 0.56 if result != "unknown" else 0.0

    dbg = {
        "confidence": confidence,
        "visible_ratio": visible_ratio,
        "noise_info": noise_info,
        "keypoints": {
            "head_y": head_y,
            "shoulder": (sh_x, sh_y),
            "hip": (hip_x, hip_y),
            "knee": (knee_x, knee_y),
            "ankle_y": ankle_y,
        }
    }

    if return_debug:
        return result, dbg
    return result, confidence




# def posture_from_keypoints(
    # frame: np.ndarray,
    # head_group: Tuple[int, ...] = (0, 1, 2, 3, 4),
    # shoulder_idxs: Tuple[int, ...] = (5, 6),
    # hip_idxs: Tuple[int, ...] = (11, 12),
    # knee_idxs: Tuple[int, ...] = (13, 14),
    # ankle_idxs: Tuple[int, ...] = (15, 16),
    # lying_tilt_deg: float = 60.0,
    # side_lying_ratio: float = 0.9,
    # sitting_hip_knee_ratio: float = 0.18,
    # collinear_ratio: float = 0.22,
    # conf_thresh: float = 0.3,
    # return_debug: bool = False
# ):
    # """
    # 输入单帧 17x3 (x, y, conf)；y 向下增大。
    # 返回：
      # - 默认：('standing'|'sitting'|'lying'|'unknown', dbg_dict)
      # - dbg_dict 中含中间量与可见关键点比例 visible_ratio
    # """
    # n = frame.shape[0]
    # conf = frame[:, 2] if frame.shape[1] >= 3 else np.ones(n, dtype=np.float32)

    # def avg_y(idxs):
        # ys = [frame[i, 1] for i in idxs
              # if 0 <= i < n and conf[i] >= conf_thresh and np.isfinite(frame[i, 1])]
        # return safe_mean(ys)

    # def avg_xy(idxs):
        # xs = [frame[i, 0] for i in idxs
              # if 0 <= i < n and conf[i] >= conf_thresh and np.isfinite(frame[i, 0])]
        # ys = [frame[i, 1] for i in idxs
              # if 0 <= i < n and conf[i] >= conf_thresh and np.isfinite(frame[i, 1])]
        # return (safe_mean(xs), safe_mean(ys))

    # head_y = avg_y(head_group)
    # sh_x, sh_y = avg_xy(shoulder_idxs)
    # hip_x, hip_y = avg_xy(hip_idxs)
    # knee_x, knee_y = avg_xy(knee_idxs)
    # ankle_y = avg_y(ankle_idxs)

    # # 可见摘要与比例（用于融合权重）
    # vis_list = [head_y, sh_y, hip_y, knee_y, ankle_y]
    # visible_cnt = sum([0 if math.isnan(v) else 1 for v in vis_list])
    # visible_ratio = visible_cnt / 5.0

    # if any([math.isnan(v) for v in [sh_y, hip_y]]) or (math.isnan(head_y) and math.isnan(knee_y) and math.isnan(ankle_y)):
        # dbg = {
            # 'reason': 'insufficient_keypoints',
            # 'visible_ratio': visible_ratio,
            # 'head_y': head_y, 'sh_y': sh_y, 'hip_y': hip_y, 'knee_y': knee_y, 'ankle_y': ankle_y
        # }
        # return ('unknown', dbg) if return_debug else 'unknown'

    # # 身高估计
    # body_h = None
    # if not math.isnan(ankle_y):
        # if not math.isnan(head_y): body_h = abs(ankle_y - head_y)
        # elif not math.isnan(sh_y): body_h = abs(ankle_y - sh_y)
    # if body_h is None or body_h < 1e-3:
        # body_h = abs(hip_y - sh_y) if not math.isnan(hip_y) and not math.isnan(sh_y) else 1.0

    # # 躯干倾角
    # dx = hip_x - sh_x
    # dy = hip_y - sh_y
    # trunk_tilt_deg = math.degrees(math.atan2(abs(dx), abs(dy) + 1e-6))

    # # 扁平度
    # ys_to_check = [v for v in [sh_y, hip_y, knee_y] if not math.isnan(v)]
    # y_span_ratio = None
    # flat_ok = False
    # if len(ys_to_check) >= 2:
        # y_span = max(ys_to_check) - min(ys_to_check)
        # y_span_ratio = y_span / max(body_h, 1.0)
        # flat_ok = (y_span_ratio <= collinear_ratio)

    # # 髋-膝距离（相对身高）
    # hip_knee_dy_ratio = None
    # if not math.isnan(knee_y):
        # hip_knee_dy_ratio = (knee_y - hip_y) / max(body_h, 1.0)

    # # 侧躺：x 跨度/身高
    # xs_to_check = [v for v in [sh_x, hip_x, knee_x] if not math.isnan(v)]
    # x_span_ratio = None
    # if len(xs_to_check) >= 2:
        # x_span = max(xs_to_check) - min(xs_to_check)
        # x_span_ratio = x_span / max(body_h, 1.0)

    # # 规则
    # if trunk_tilt_deg >= lying_tilt_deg and flat_ok:
        # result = 'lying'
    # elif x_span_ratio is not None and x_span_ratio >= side_lying_ratio:
        # result = 'lying'
    # elif hip_knee_dy_ratio is not None and (hip_knee_dy_ratio <= sitting_hip_knee_ratio) and (trunk_tilt_deg < lying_tilt_deg):
        # result = 'sitting'
    # elif trunk_tilt_deg < lying_tilt_deg:
        # result = 'standing'
    # else:
        # result = 'unknown'

    # dbg = {
        # 'trunk_tilt_deg': round(trunk_tilt_deg, 3),
        # 'body_h': round(float(body_h), 3) if np.isfinite(body_h) else body_h,
        # 'y_span_ratio': round(float(y_span_ratio), 4) if y_span_ratio is not None else None,
        # 'x_span_ratio': round(float(x_span_ratio), 4) if x_span_ratio is not None else None,
        # 'flat_ok': bool(flat_ok),
        # 'hip_knee_dy_ratio': round(float(hip_knee_dy_ratio), 4) if hip_knee_dy_ratio is not None else None,
        # 'head_y': round(float(head_y), 2) if np.isfinite(head_y) else None,
        # 'sh_y': round(float(sh_y), 2) if np.isfinite(sh_y) else None,
        # 'hip_y': round(float(hip_y), 2) if np.isfinite(hip_y) else None,
        # 'knee_y': round(float(knee_y), 2) if np.isfinite(knee_y) else None,
        # 'ankle_y': round(float(ankle_y), 2) if np.isfinite(ankle_y) else None,
        # 'visible_ratio': round(float(visible_ratio), 3)
    # }
    # return (result, dbg) if return_debug else result
