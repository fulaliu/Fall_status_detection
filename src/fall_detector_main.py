#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
import json
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from rclpy.logging import LoggingSeverity

from geometry_msgs.msg import PolygonStamped
from std_msgs.msg import String, Bool

from pose_module import posture_from_keypoints
from yolo_module import vote_posture_from_boxes, PostureVote, parse_yolo_message_to_boxes
from vision_msgs.msg import Detection2DArray

def get_stamp_seconds(msg) -> float:
    t = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
    return t if t > 0.0 else None

class FallDetectorNode(Node):
    """
    订阅：
      - /pose_estimation_points (geometry_msgs/PolygonStamped, 17点)
      - /yolo/detections (vision_msgs/Detection2DArray 或 std_msgs/String(JSON))
    融合骨架与YOLO投票，输出：
      - /posture_state (String): standing/sitting/lying/unknown
      - /fall_detected (Bool): 跌倒
      - /fall_detector/debug (String): JSON调试信息
    """

    def __init__(self):
        super().__init__('fall_detector_node')

        # -------- 参数 --------
        self.declare_parameter('pose_topic', '/pose_estimation_points')
        self.declare_parameter('yolo_topic', '/yolo_detect_result')
        self.declare_parameter('yolo_msg_type', 'vision_msgs')   # 'auto'|'vision_msgs'|'json'
        self.declare_parameter('img_width', 0)            # 可选：用于cy_ratio
        self.declare_parameter('img_height', 0)

        self.declare_parameter('hold_sec', 3.0)
        self.declare_parameter('keypoint_count', 17)

        # 骨架索引
        self.declare_parameter('head_group', [0, 1, 2, 3, 4])
        self.declare_parameter('shoulder_idxs', [5, 6])
        self.declare_parameter('hip_idxs', [11, 12])
        self.declare_parameter('knee_idxs', [13, 14])
        self.declare_parameter('ankle_idxs', [15, 16])

        # 骨架阈值
        self.declare_parameter('lying_tilt_deg', 60.0)
        self.declare_parameter('sitting_hip_knee_ratio', 0.18)
        self.declare_parameter('collinear_ratio', 0.22)
        self.declare_parameter('side_lying_ratio', 0.9)
        self.declare_parameter('conf_thresh', 0.3)

        # YOLO阈值
        self.declare_parameter('ar_stand', 1.30)
        self.declare_parameter('ar_mid_low', 0.85)
        self.declare_parameter('ar_lying', 0.65)
        self.declare_parameter('side_w_over_h', 1.40)
        self.declare_parameter('yolo_low_score_drop', 0.30)
        self.declare_parameter('center_low_ratio', 0.70)

        # 融合权重（根据可见比例动态调整为上限系数）
        self.declare_parameter('w_skel_hi', 0.7)
        self.declare_parameter('w_box_hi', 0.7)

        # 其他
        self.declare_parameter('reset_on_unknown', True)
        self.declare_parameter('debug_enable', True)
        self.declare_parameter('debug_throttle_sec', 0.5)
        self.declare_parameter('debug_publish', True)
        self.declare_parameter('debug_log_level', 'DEBUG')

        # 读取参数
        self.pose_topic = self.get_parameter('pose_topic').value
        self.yolo_topic = self.get_parameter('yolo_topic').value
        self.yolo_msg_type = str(self.get_parameter('yolo_msg_type').value)
        self.img_w = int(self.get_parameter('img_width').value)
        self.img_h = int(self.get_parameter('img_height').value)

        self.hold_sec = float(self.get_parameter('hold_sec').value)
        self.keypoint_count = int(self.get_parameter('keypoint_count').value)

        self.head_group = tuple(int(i) for i in self.get_parameter('head_group').value)
        self.shoulder_idxs = tuple(int(i) for i in self.get_parameter('shoulder_idxs').value)
        self.hip_idxs = tuple(int(i) for i in self.get_parameter('hip_idxs').value)
        self.knee_idxs = tuple(int(i) for i in self.get_parameter('knee_idxs').value)
        self.ankle_idxs = tuple(int(i) for i in self.get_parameter('ankle_idxs').value)

        self.lying_tilt_deg = float(self.get_parameter('lying_tilt_deg').value)
        self.sitting_hip_knee_ratio = float(self.get_parameter('sitting_hip_knee_ratio').value)
        self.collinear_ratio = float(self.get_parameter('collinear_ratio').value)
        self.side_lying_ratio = float(self.get_parameter('side_lying_ratio').value)
        self.conf_thresh = float(self.get_parameter('conf_thresh').value)

        self.ar_stand = float(self.get_parameter('ar_stand').value)
        self.ar_mid_low = float(self.get_parameter('ar_mid_low').value)
        self.ar_lying = float(self.get_parameter('ar_lying').value)
        self.side_w_over_h = float(self.get_parameter('side_w_over_h').value)
        self.yolo_low_score_drop = float(self.get_parameter('yolo_low_score_drop').value)
        self.center_low_ratio = float(self.get_parameter('center_low_ratio').value)

        self.w_skel_hi = float(self.get_parameter('w_skel_hi').value)
        self.w_box_hi = float(self.get_parameter('w_box_hi').value)

        self.reset_on_unknown = bool(self.get_parameter('reset_on_unknown').value)
        self.debug_enable = bool(self.get_parameter('debug_enable').value)
        self.debug_throttle_sec = float(self.get_parameter('debug_throttle_sec').value)
        self.debug_publish = bool(self.get_parameter('debug_publish').value)

        dbg_level = str(self.get_parameter('debug_log_level').value).upper().strip()
        level_map = {
            'DEBUG': LoggingSeverity.DEBUG,
            'INFO': LoggingSeverity.INFO,
            'WARN': LoggingSeverity.WARN,
            'WARNING': LoggingSeverity.WARN,
            'ERROR': LoggingSeverity.ERROR
        }
        if dbg_level in level_map:
            self.get_logger().set_level(level_map[dbg_level])

        # 发布者
        self.pub_posture = self.create_publisher(String, '/posture_state', 10)
        self.pub_fall = self.create_publisher(Bool, '/fall_detected', 10)
        self.pub_debug = self.create_publisher(String, '/fall_detector/debug', 10) if self.debug_publish else None

        # 订阅者
        qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                         history=HistoryPolicy.KEEP_LAST,
                         depth=10)
        self.sub_pose = self.create_subscription(PolygonStamped, self.pose_topic, self.cb_pose, qos)
        self.sub_yolo_vm = self.create_subscription(Detection2DArray, self.yolo_topic, self.cb_yolo_vm, qos)

        # 状态变量
        self.lying_since: float = None
        self.last_fall_state: bool = False
        self._last_debug_log_time: float = 0.0

        self.last_pose_vote: Tuple[str, dict, float] = ('unknown', {}, 0.0)  # (label, dbg, timestamp)
        self.last_box_vote: Tuple[Optional[PostureVote], float] = (None, 0.0)  # (vote, timestamp)

        self.get_logger().info(
            f'[fall_detector] pose_topic={self.pose_topic}, yolo_topic={self.yolo_topic}({self.yolo_msg_type}), '
            f'hold_sec={self.hold_sec}, img=({self.img_w}x{self.img_h})'
        )

    # -------- 订阅回调 --------
    def cb_pose(self, msg: PolygonStamped):
        pts = msg.polygon.points
        if len(pts) < self.keypoint_count:
            self.get_logger().warn(f'keypoints {len(pts)} < expected {self.keypoint_count}')
            return

        t_now = get_stamp_seconds(msg) or (self.get_clock().now().nanoseconds * 1e-9)

        arr = np.zeros((self.keypoint_count, 3), dtype=np.float32)
        for i in range(self.keypoint_count):
            arr[i, 0] = float(pts[i].x)
            arr[i, 1] = float(pts[i].y)
            arr[i, 2] = 1.0

        posture, dbg = posture_from_keypoints(
            arr,
            head_group=self.head_group,
            shoulder_idxs=self.shoulder_idxs,
            hip_idxs=self.hip_idxs,
            knee_idxs=self.knee_idxs,
            ankle_idxs=self.ankle_idxs,
            lying_tilt_deg=self.lying_tilt_deg,
            sitting_hip_knee_ratio=self.sitting_hip_knee_ratio,
            collinear_ratio=self.collinear_ratio,
            side_lying_ratio=self.side_lying_ratio,
            conf_thresh=self.conf_thresh,
            return_debug=True
        )
        self.last_pose_vote = (posture, dbg, t_now)
        self._update_and_publish(t_now)

    def cb_yolo_vm(self, msg):
      
        t_now = get_stamp_seconds(msg) or (self.get_clock().now().nanoseconds * 1e-9)
       
        boxes = parse_yolo_message_to_boxes(msg,  self.yolo_msg_type)
        vote  = vote_posture_from_boxes(boxes)
        self.last_box_vote = (vote, t_now)
        self._update_and_publish(t_now)

    # -------- 融合 & 跌倒判定 --------
    def _update_and_publish(self, t_now: float):
        posture, dbg, _ = self.last_pose_vote
        box_vote, _ = self.last_box_vote

        # 动态权重
        vis_ratio = float(dbg.get('visible_ratio', 0.0)) if dbg else 0.0
        w_skel = self.w_skel_hi * vis_ratio
        w_box = self.w_box_hi * (1.0 - vis_ratio)

        scores = {'standing': 0.0, 'sitting': 0.0, 'lying': 0.0, 'unknown': 0.0}
        # 骨架投票
        if posture in scores:
            scores[posture] += w_skel * 0.8  # 骨架基准置信度给0.8（可调）

        # YOLO投票
        yolo_metrics = None
        if box_vote:
            scores[box_vote.label] += w_box * box_vote.conf
            yolo_metrics = box_vote.metrics

        final_label = max(scores.items(), key=lambda kv: kv[1])[0]
        final_conf = scores[final_label]

        # 跌倒窗口（以融合标签为准）
        prev_lying_since = self.lying_since
        if final_label == 'lying':
            if self.lying_since is None:
                self.lying_since = t_now
                self.get_logger().debug(f'enter lying @ {t_now:.3f}s')
        else:
            if final_label != 'unknown' or self.reset_on_unknown:
                if self.lying_since is not None:
                    self.get_logger().debug(f'exit lying @ {t_now:.3f}s; lasted {(t_now - self.lying_since):.3f}s')
                self.lying_since = None

        # 达到阈值？
        is_fall = False
        duration = None
        if self.lying_since is not None:
            duration = t_now - self.lying_since
            if duration >= self.hold_sec:
                is_fall = True

        # 发布姿态（每帧）
        self.pub_posture.publish(String(data=final_label))

        # Debug（节流）
        if self.debug_enable and (t_now - self._last_debug_log_time) >= max(self.debug_throttle_sec, 1e-3):
            debug_obj = {
                't': round(t_now, 3),
                'posture': final_label,
                'posture_conf': round(final_conf, 3),
                'fall': is_fall,
                'lying_since': round(self.lying_since, 3) if self.lying_since is not None else None,
                'duration': round(duration, 3) if duration is not None else None,
                'metrics': dbg or {},
                'yolo_metrics': yolo_metrics or {},
                'scores': {k: round(v, 3) for k, v in scores.items(),
                'vis_ratio': round(vis_ratio,3)}
            }
            debug_json = json.dumps(debug_obj, ensure_ascii=False)
            self.get_logger().debug(debug_json)
            if self.pub_debug is not None:
                self.pub_debug.publish(String(data=debug_json))
            self._last_debug_log_time = t_now

        # 边沿触发发布
        if is_fall != self.last_fall_state:
            self.pub_fall.publish(Bool(data=is_fall))
            self.last_fall_state = is_fall

def main():
    rclpy.init()
    try:
        node = FallDetectorNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        rclpy.shutdown()

if __name__ == '__main__':
    main()
