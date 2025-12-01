
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import math
import json
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict, Any

# 可选：vision_msgs 支持
try:
    from vision_msgs.msg import Detection2DArray
    VISION_MSGS_AVAILABLE = True
except Exception:
    VISION_MSGS_AVAILABLE = False

from std_msgs.msg import String

# -----------------------------
# 可选的标签文件（不改变 API）
# 支持环境变量 YOLO_LABEL_FILE 或 LABEL_FILE：
# - .yaml/.yml: {0: "person", 1: "bicycle", ...}
# - .txt: 每行一个标签，按索引映射
# -----------------------------
_LABEL_MAP: Dict[int, str] = {}
_LABEL_MAP_LOADED: bool = False

def _load_label_map_once() -> None:
    """按需懒加载标签映射（仅首次）。不改变用户函数 API。"""
    global _LABEL_MAP_LOADED, _LABEL_MAP
    if _LABEL_MAP_LOADED:
        return
    _LABEL_MAP_LOADED = True

    #path = os.environ.get("YOLO_LABEL_FILE") or os.environ.get("LABEL_FILE")
    path = "/opt/coco8.yaml"
    if not path or not os.path.exists(path):
        return

    try:
        if path.endswith((".yaml", ".yml")):
            import yaml  # 若运行环境无 yaml，可去掉该分支或改用 json
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            # 允许键是字符串或数字
            for k, v in data.items():
                try:
                    _LABEL_MAP[int(k)] = str(v)
                except Exception:
                    continue
        else:
            # 逐行标签文件
            with open(path, "r", encoding="utf-8") as f:
                lines = [ln.strip() for ln in f.readlines()]
            for idx, name in enumerate(lines):
                if name:
                    _LABEL_MAP[idx] = name
    except Exception:
        # 标签加载失败时静默回退
        _LABEL_MAP = {}

@dataclass
class Box:
    x: float  # 左上 x
    y: float  # 左上 y
    w: float
    h: float
    score: float
    cls: str  # 期望 'person' 或其它类别字符串

@dataclass
class PostureVote:
    label: str            # 'standing'|'sitting'|'lying'|'unknown'
    conf: float           # [0,1]
    reason: str           # 简短说明
    metrics: Dict[str, Any]

def _vote_from_one_box(
    box: Box,
    img_w: Optional[int] = None,
    img_h: Optional[int] = None,
    ar_stand: float = 1.30,
    ar_mid_low: float = 0.85,
    ar_lying: float = 0.65,
    side_w_over_h: float = 1.40,
    low_score_drop: float = 0.30,
    center_low_ratio: float = 0.70,
) -> Optional[PostureVote]:
    # 低分/异常框直接丢弃
    if box.score < low_score_drop or box.w <= 1 or box.h <= 1:
        return None

    ar = box.h / (box.w + 1e-6)      # 高/宽
    wh = box.w / (box.h + 1e-6)      # 宽/高
    cx = box.x + 0.5 * box.w
    cy = box.y + 0.5 * box.h
    cy_ratio = (cy / img_h) if (img_h and img_h > 0) else None

    label, base_conf = 'unknown', 0.4
    if ar >= ar_stand:
        label, base_conf = 'standing', min(1.0, 0.6 + 0.2 * (ar - ar_stand))
    elif ar < ar_lying:
        label, base_conf = 'lying', min(1.0, 0.6 + 0.3 * (ar_lying - ar))
    elif ar_mid_low <= ar < ar_stand:
        label, base_conf = 'sitting', 0.55

    # 侧躺强化（宽显著大于高）
    if wh >= side_w_over_h and label != 'standing':
        label = 'lying'
        base_conf = max(base_conf, 0.65)

    # 框中心靠下（偏坐/躺）
    if cy_ratio is not None and cy_ratio >= center_low_ratio and label in ('standing', 'unknown'):
        label = 'sitting'
        base_conf = max(base_conf, 0.6)

    metrics = {
        'ar_h_over_w': round(ar, 3),
        'w_over_h': round(wh, 3),
        'cy_ratio': round(float(cy_ratio), 3) if cy_ratio is not None else None,
        'box_score': round(box.score, 3),
        'cls': box.cls
    }
    return PostureVote(label=label, conf=float(round(base_conf, 3)),
                       reason=f"ar={ar:.2f}, w/h={wh:.2f}, cy_ratio={metrics['cy_ratio']}",
                       metrics=metrics)

def parse_yolo_message_to_boxes(
    msg,
    msg_type: str = 'auto'  # 'auto' | 'vision_msgs' | 'json'
) -> List[Box]:
    """
    将 YOLO 输出话题解析为统一 Box 列表。
    参考 A 代码的发布约定：
      - 订ect_result : vision_msgs/Detection2DArray（bbox.center 为 CXY，size 为 WH；结果在 results.hypothesis）
        * A 代码发布：hypothesis.score、hypothesis.class_id（字符串标签）
      - 兼容 std_msgs/String(JSON)：形如 [{"bbox":[x,y,w,h],"class":"person","score":0.9}, ...]
    """
    _load_label_map_once()

    boxes: List[Box] = []

    # 自动识别类型
    if msg_type == 'auto':
        if VISION_MSGS_AVAILABLE and isinstance(msg, Detection2DArray):
            msg_type = 'vision_msgs'
        elif isinstance(msg, String):
            msg_type = 'json'
        else:
            msg_type = 'unknown'

    # -----------------------------
    # vision_msgs/Detection2DArray
    # -----------------------------
    if msg_type == 'vision_msgs' and VISION_MSGS_AVAILABLE and isinstance(msg, Detection2DArray):
        for det in getattr(msg, "detections", []):
            # 取第一个假设结果（A 代码即如此）；如需过滤 'person' 可在后续 vote 阶段处理
            label_raw = None
            score = 1.0
            try:
                if det.results:
                    hypo = det.results[0].hypothesis
                    # A 代码使用 hypo.class_id 存入类别字符串
                    label_raw = getattr(hypo, "class_id", None)
                    score = float(getattr(hypo, "score", 1.0))
            except Exception:
                pass

            # 兼容某些旧版字段（极少数管线）
            if label_raw in (None, ""):
                try:
                    label_raw = det.results[0].id  # 有的消息把 id 放在 results[0].id
                except Exception:
                    label_raw = "person"

            # label 解析：字符串优先；数字则查表
            label_str = "person"
            try:
                # 纯数字或可转 int 的情况
                if isinstance(label_raw, (int, float)) or (isinstance(label_raw, str) and label_raw.strip().isdigit()):
                    idx = int(label_raw)
                    label_str = _LABEL_MAP.get(idx, str(idx))
                elif isinstance(label_raw, str) and label_raw.strip():
                    label_str = label_raw.strip()
                else:
                    label_str = "person"
            except Exception:
                label_str = "person"
                
            if label_str != "person":
                continue

            # bbox: 支持两种字段路径
            bbox = getattr(det, "bbox", None)
            if bbox is None:
                continue
            # size
            w = float(getattr(bbox, "size_x", 0.0))
            h = float(getattr(bbox, "size_y", 0.0))
            # center: 兼容 center.position.{x,y} 与 center.{x,y}
            cx = None
            cy = None
            try:
                center = getattr(bbox, "center")
                # A 代码走的是 center.position.x/y
                pos = getattr(center, "position", None)
                if pos is not None:
                    cx = float(getattr(pos, "x"))
                    cy = float(getattr(pos, "y"))
                else:
                    cx = float(getattr(center, "x"))
                    cy = float(getattr(center, "y"))
            except Exception:
                cx = cy = None

            if cx is None or cy is None or w <= 0 or h <= 0:
                continue

            x = cx - 0.5 * w
            y = cy - 0.5 * h
            boxes.append(Box(x=x, y=y, w=w, h=h, score=score, cls=label_str))

    # -----------------------------
    # std_msgs/String(JSON)
    # -----------------------------
    elif msg_type == 'json' and isinstance(msg, String):
        try:
            arr = json.loads(msg.data)
            for it in arr:
                bb = it.get('bbox', [0, 0, 0, 0])
                score = float(it.get('score', 1.0))
                label_raw = it.get('class', it.get('class_id', it.get('id', 'person')))
                # 同样做数字→字符串映射
                if isinstance(label_raw, (int, float)) or (isinstance(label_raw, str) and label_raw.strip().isdigit()):
                    idx = int(label_raw)
                    label_str = _LABEL_MAP.get(idx, str(idx))
                elif isinstance(label_raw, str) and label_raw.strip():
                    label_str = label_raw.strip()
                else:
                    label_str = "person"
                boxes.append(Box(x=float(bb[0]), y=float(bb[1]),
                                 w=float(bb[2]), h=float(bb[3]),
                                 score=score, cls=label_str))
        except Exception:
            # JSON 解析失败则返回空
            pass

    # 其它类型：保持空列表
    return boxes

def vote_posture_from_boxes(
    boxes: List[Box],
    img_w: Optional[int] = None,
    img_h: Optional[int] = None,
    ar_stand: float = 1.30,
    ar_mid_low: float = 0.85,
    ar_lying: float = 0.65,
    side_w_over_h: float = 1.40,
    low_score_drop: float = 0.30,
    center_low_ratio: float = 0.70
) -> Optional[PostureVote]:
    """
    选取最高分的 'person' 框做姿态投票。
    """
    person_boxes = [b for b in boxes if b.score >= low_score_drop]
    if not person_boxes:
        return None
    b = max(person_boxes, key=lambda x: x.score)
    return _vote_from_one_box(
        b, img_w=img_w, img_h=img_h,
        ar_stand=ar_stand, ar_mid_low=ar_mid_low, ar_lying=ar_lying,
        side_w_over_h=side_w_over_h, low_score_drop=low_score_drop, center_low_ratio=center_low_ratio
    )
