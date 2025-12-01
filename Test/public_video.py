
#!/usr/bin/env python3
import os
import time
from typing import Optional

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from builtin_interfaces.msg import Time as RosTime

from sensor_msgs.msg import Image
from cv_bridge import CvBridge

# 可选：image_transport 压缩发布
try:
    from image_transport import ImageTransport
    IMAGE_TRANSPORT_AVAILABLE = True
except Exception:
    IMAGE_TRANSPORT_AVAILABLE = False


class VideoImagePublisher(Node):
    """
    从视频文件读取帧并发布到 ROS2 Image 话题的节点。
    支持：
      - 循环播放
      - 指定发布帧率（与视频原始帧率不同亦可）
      - 跳帧（frame_skip）
      - 选择编码（bgr8 / rgb8）
      - 使用视频时间戳或系统时间戳
      - 可选 image_transport（compressed/raw）
    """

    def __init__(self):
        super().__init__('video_image_publisher')

        # ---------------- Parameters ----------------
        self.declare_parameter('video_path', '')
        self.declare_parameter('topic_name', '/camera/image_raw')
        self.declare_parameter('publish_fps', 30.0)         # 发布频率（Hz）
        self.declare_parameter('loop', True)                # 播放到末尾是否循环
        self.declare_parameter('frame_skip', 0)             # 每次读取后跳过的帧数
        self.declare_parameter('encoding', 'bgr8')          # 'bgr8' or 'rgb8'
        self.declare_parameter('stamp_from_video', False)   # 使用视频时间戳
        self.declare_parameter('use_image_transport', False)# 使用 image_transport
        self.declare_parameter('image_transport_hint', 'raw')  # 'raw' or 'compressed'
        self.declare_parameter('qos_reliability', 'reliable')  # 'reliable' or 'best_effort'
        self.declare_parameter('qos_history', 'keep_last')     # 'keep_last' or 'keep_all'
        self.declare_parameter('qos_depth', 10)                # QoS depth
        self.declare_parameter('resize_width', 0)           # 0 表示不缩放
        self.declare_parameter('resize_height', 0)
        self.declare_parameter('sleep_on_eof_sec', 0.5)     # 到末尾时短暂休眠（循环播放时）
        self.declare_parameter('log_every_n', 100)          # 日志输出间隔

        # 读取参数
        self.video_path = self.get_parameter('video_path').get_parameter_value().string_value
        self.topic_name = self.get_parameter('topic_name').get_parameter_value().string_value
        self.publish_fps = float(self.get_parameter('publish_fps').get_parameter_value().double_value)
        self.loop = bool(self.get_parameter('loop').get_parameter_value().bool_value)
        self.frame_skip = int(self.get_parameter('frame_skip').get_parameter_value().integer_value)
        self.encoding = self.get_parameter('encoding').get_parameter_value().string_value
        self.stamp_from_video = bool(self.get_parameter('stamp_from_video').get_parameter_value().bool_value)
        self.use_image_transport = bool(self.get_parameter('use_image_transport').get_parameter_value().bool_value)
        self.transport_hint = self.get_parameter('image_transport_hint').get_parameter_value().string_value
        qos_rel = self.get_parameter('qos_reliability').get_parameter_value().string_value
        qos_hist = self.get_parameter('qos_history').get_parameter_value().string_value
        qos_depth = int(self.get_parameter('qos_depth').get_parameter_value().integer_value)
        self.resize_w = int(self.get_parameter('resize_width').get_parameter_value().integer_value)
        self.resize_h = int(self.get_parameter('resize_height').get_parameter_value().integer_value)
        self.sleep_on_eof_sec = float(self.get_parameter('sleep_on_eof_sec').get_parameter_value().double_value)
        self.log_every_n = int(self.get_parameter('log_every_n').get_parameter_value().integer_value)

        if not os.path.isfile(self.video_path):
            raise FileNotFoundError(f'video_path not found: {self.video_path}')

        # 组 QoS
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE if qos_rel == 'reliable' else ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST if qos_hist == 'keep_last' else HistoryPolicy.KEEP_ALL,
            depth=qos_depth
        )

        # Publisher
        if self.use_image_transport and IMAGE_TRANSPORT_AVAILABLE:
            self.it = ImageTransport(self)
            # image_transport 会根据 hint 决定 raw/compressed
            self.publisher = self.it.advertise(self.topic_name, 1, self.transport_hint)
            self.get_logger().info(f'Using image_transport ({self.transport_hint}) on {self.topic_name}')
        else:
            self.publisher = self.create_publisher(Image, self.topic_name, qos_profile)

        self.bridge = CvBridge()

        # 打开视频
        self.cap = cv2.VideoCapture(self.video_path)
        if not self.cap.isOpened():
            raise RuntimeError(f'Failed to open video: {self.video_path}')
        self.native_fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.get_logger().info(
            f'Opened video: {self.video_path}, frames={self.frame_count}, native_fps={self.native_fps:.2f}'
        )

        # 发布定时器
        self.period = 1.0 / max(self.publish_fps, 1e-3)
        self.timer = self.create_timer(self.period, self._on_timer)

        # 计数与时间戳基准
        self.i = 0
        self.start_wall_time = time.time()

    # ------------------ 读取与发布 ------------------
    def _read_next_frame(self) -> Optional[np.ndarray]:
        ret, frame = self.cap.read()
        if not ret:
            if self.loop:
                # 回绕
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self.i = 0
                time.sleep(self.sleep_on_eof_sec)
                ret, frame = self.cap.read()
                if not ret:
                    return None
            else:
                return None

        # 跳帧
        for _ in range(self.frame_skip):
            ret2, _ = self.cap.read()
            if not ret2:
                break

        # 可选缩放
        if self.resize_w > 0 and self.resize_h > 0:
            frame = cv2.resize(frame, (self.resize_w, self.resize_h), interpolation=cv2.INTER_LINEAR)

        # 颜色编码
        if self.encoding == 'rgb8':
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        return frame

    def _make_stamp(self) -> RosTime:
        # 使用视频的时间戳（基于帧序号与原始 fps），或系统时间戳
        if self.stamp_from_video:
            t = self.i / max(self.native_fps, 1e-6)
            sec = int(t)
            nanosec = int((t - sec) * 1e9)
            return RosTime(sec=sec, nanosec=nanosec)
        else:
            now = self.get_clock().now().to_msg()
            return now

    def _on_timer(self):
        frame = self._read_next_frame()
        if frame is None:
            # EOF 且不循环：停止计时器
            if not self.loop:
                self.get_logger().info('Reached EOF, stopping publisher.')
                self.timer.cancel()
            return

        # 转消息并发布
        try:
            msg = self.bridge.cv2_to_imgmsg(frame, encoding=self.encoding)
            msg.header.stamp = self._make_stamp()
            msg.header.frame_id = 'video_frame'
            self.publisher.publish(msg)
        except Exception as e:
            self.get_logger().error(f'Publish failed: {e}')
            return

        self.i += 1
        if self.i % max(self.log_every_n, 1) == 0:
            self.get_logger().info(f'Published frame {self.i} on {self.topic_name}')

    # ------------------ 关闭 ------------------
    def destroy_node(self):
        try:
            if self.cap is not None:
                self.cap.release()
        except Exception:
            pass
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = VideoImagePublisher()
        rclpy.spin(node)
    except Exception as e:
        if node:
            node.get_logger().fatal(str(e))
        else:
            print(f'[FATAL] {e}')
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()
