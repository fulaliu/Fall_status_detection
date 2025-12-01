
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import time
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2

INTERP_MAP = {
    "nearest": cv2.INTER_NEAREST,
    "linear":  cv2.INTER_LINEAR,
    "area":    cv2.INTER_AREA,
    "cubic":   cv2.INTER_CUBIC,
    "lanczos": cv2.INTER_LANCZOS4,
}

class ImageFilePublisher(Node):
    def __init__(
        self,
        image_path: str,
        loop: bool = False,
        rate_hz: float = 10.0,
        frame_id: str = "camera",
        encoding: str = "bgr8",
        # ---- 新增：resize 参数 ----
        width: int = None,
        height: int = None,
        scale: float = None,
        keep_aspect: bool = False,
        interp: str = "area",     # 默认 area，适合缩小
    ):
        super().__init__('image_file_publisher')

        qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )
        self.pub = self.create_publisher(Image, 'image_raw', qos)

        self.bridge = CvBridge()
        self.image_path = image_path
        self.loop = loop
        self.rate_hz = max(0.1, float(rate_hz))
        self.frame_id = frame_id
        self.encoding = encoding.lower().strip()

        self.width = width
        self.height = height
        self.scale = scale
        self.keep_aspect = keep_aspect
        self.interp = INTERP_MAP.get(interp.lower(), cv2.INTER_AREA)

        if not os.path.isfile(self.image_path):
            raise FileNotFoundError(f"图片不存在: {self.image_path}")

        # --- 读取 ---
        read_flag = cv2.IMREAD_COLOR
        if self.encoding == "mono8":
            read_flag = cv2.IMREAD_GRAYSCALE
        elif self.encoding in ("rgba8", "bgra8"):
            read_flag = cv2.IMREAD_UNCHANGED

        cv_img = cv2.imread(self.image_path, read_flag)
        if cv_img is None:
            raise RuntimeError(f"无法读取图片或格式不支持: {self.image_path}")

        # --- 编码转换 ---
        cv_img = self._convert_encoding(cv_img, self.encoding)

        # --- 尺寸调整 ---
        cv_img = self._resize_if_needed(cv_img)

        self.cv_img = cv_img
        h, w = self.cv_img.shape[:2]
        self.get_logger().info(
            f"已加载图片: {self.image_path} | shape={h}x{w} | encoding={self.encoding}"
        )

        if self.loop:
            period = 1.0 / self.rate_hz
            self.timer = self.create_timer(period, self._publish_once)
        else:
            self._publish_once()
            time.sleep(0.4)
            rclpy.shutdown()

    # --- 编码转换 ---
    def _convert_encoding(self, cv_img, encoding: str):
        if encoding == "bgr8":
            if len(cv_img.shape) == 2:
                cv_img = cv2.cvtColor(cv_img, cv2.COLOR_GRAY2BGR)
        elif encoding == "rgb8":
            if len(cv_img.shape) == 2:
                cv_img = cv2.cvtColor(cv_img, cv2.COLOR_GRAY2RGB)
            else:
                cv_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        elif encoding == "mono8":
            if len(cv_img.shape) == 3 and cv_img.shape[2] == 3:
                cv_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
            elif len(cv_img.shape) == 3 and cv_img.shape[2] == 4:
                cv_img = cv2.cvtColor(cv_img, cv2.COLOR_BGRA2GRAY)
        elif encoding == "rgba8":
            if len(cv_img.shape) == 2:
                cv_img = cv2.cvtColor(cv_img, cv2.COLOR_GRAY2RGBA)
            elif len(cv_img.shape) == 3 and cv_img.shape[2] == 3:
                cv_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGBA)
        elif encoding == "bgra8":
            if len(cv_img.shape) == 2:
                cv_img = cv2.cvtColor(cv_img, cv2.COLOR_GRAY2BGRA)
            elif len(cv_img.shape) == 3 and cv_img.shape[2] == 3:
                cv_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2BGRA)
        else:
            raise ValueError(
                f"不支持的 encoding: {encoding}（支持：bgr8, rgb8, mono8, rgba8, bgra8）"
            )
        return cv_img

    # --- 尺寸调整逻辑 ---
    def _resize_if_needed(self, cv_img):
        h0, w0 = cv_img.shape[:2]

        # 三种输入方式：
        # 1) scale：按比例缩放
        # 2) width/height：直接设定目标尺寸
        # 3) keep_aspect：在只给定一个维度时保持比例
        if self.scale is not None:
            if self.scale <= 0:
                raise ValueError("scale 必须为正数")
            new_w = max(1, int(round(w0 * self.scale)))
            new_h = max(1, int(round(h0 * self.scale)))
            return cv2.resize(cv_img, (new_w, new_h), interpolation=self.interp)

        # 若指定 width/height
        if self.width is not None or self.height is not None:
            if self.keep_aspect:
                if self.width is not None and self.height is None:
                    ratio = self.width / float(w0)
                    new_w = self.width
                    new_h = max(1, int(round(h0 * ratio)))
                elif self.height is not None and self.width is None:
                    ratio = self.height / float(h0)
                    new_h = self.height
                    new_w = max(1, int(round(w0 * ratio)))
                else:
                    # 同时给了宽高时，优先完全匹配目标，不再保持比例
                    new_w = self.width if self.width is not None else w0
                    new_h = self.height if self.height is not None else h0
            else:
                new_w = self.width if self.width is not None else w0
                new_h = self.height if self.height is not None else h0

            # 保护
            if new_w <= 0 or new_h <= 0:
                raise ValueError("width/height 必须为正整数")
            return cv2.resize(cv_img, (int(new_w), int(new_h)), interpolation=self.interp)

        # 无需调整
        return cv_img

    def _publish_once(self):
        try:
            msg = self.bridge.cv2_to_imgmsg(self.cv_img, encoding=self.encoding)
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = self.frame_id
            self.pub.publish(msg)
            self.get_logger().info(
                f"已发布到 topic: image_raw（encoding={self.encoding}）"
            )
        except Exception as e:
            self.get_logger().error(f"发布失败: {e}")

def main():
    if len(sys.argv) < 2:
        print(
            "用法: image_file_publisher <image_path> "
            "[--loop] [--rate <hz>] [--frame <frame_id>] [--enc <encoding>] "
            "[--width <W>] [--height <H>] [--scale <S>] [--keep-aspect] [--interp <name>]"
        )
        print("示例: image_file_publisher /path/to/img.png --enc rgb8 --width 640 --keep-aspect --loop --rate 10")
        sys.exit(1)

    image_path = sys.argv[1]
    loop = ('--loop' in sys.argv)

    def get_arg(name, cast=str, default=None):
        if name in sys.argv:
            idx = sys.argv.index(name)
            if idx + 1 < len(sys.argv):
                return cast(sys.argv[idx + 1])
        return default

    rate_hz  = float(get_arg('--rate', float, 10.0) or 10.0)
    frame_id = get_arg('--frame', str, "camera") or "camera"
    encoding = get_arg('--enc',   str, "bgr8") or "bgr8"

    width  = get_arg('--width',  int, None)
    height = get_arg('--height', int, None)
    scale  = get_arg('--scale',  float, None)
    keep_aspect = ('--keep-aspect' in sys.argv)
    interp_name = get_arg('--interp', str, "area")
    if interp_name.lower() not in INTERP_MAP:
        print(f"警告: 不支持的插值 {interp_name}，使用 area")
        interp_name = "area"

    rclpy.init()
    node = ImageFilePublisher(
        image_path=image_path,
        loop=loop,
        rate_hz=rate_hz,
        frame_id=frame_id,
        encoding=encoding,
        width=width,
        height=height,
        scale=scale,
        keep_aspect=keep_aspect,
        interp=interp_name,
    )
    if loop:
        rclpy.spin(node)
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()