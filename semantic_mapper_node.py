#!/usr/bin/env python3
import json
import math
import time

import cv2
import message_filters
import numpy as np
import rclpy
import requests
from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped
from rclpy.duration import Duration
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from tf2_geometry_msgs import do_transform_point
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import Marker, MarkerArray
from nav_msgs.msg import OccupancyGrid
from rclpy.qos import DurabilityPolicy, QoSProfile


class SemanticMapperNode(Node):
    def __init__(self):
        super().__init__("semantic_mapper")

        # 可通过 ROS 参数灵活调整
        self.declare_parameter("detect_url", "http://127.0.0.1:8001/detect")
        self.declare_parameter(
            "classes",
            "sofa,couch,bed,dining table,table,chair,refrigerator,tv,bookshelf,cabinet,desk,door",
        )
        self.declare_parameter("conf", 0.48)
        self.declare_parameter("process_interval", 0.5)  # 2Hz 关键帧节流
        self.declare_parameter("merge_distance", 1.2)  # 同类物体 0.8m 内融合

        self.detect_url = self.get_parameter("detect_url").value
        self.classes_str = self.get_parameter("classes").value
        self.conf = float(self.get_parameter("conf").value)
        self.process_interval = float(self.get_parameter("process_interval").value)
        self.merge_distance = float(self.get_parameter("merge_distance").value)

        self.bridge = CvBridge()
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.fx = self.fy = self.cx = self.cy = None
        self.last_process_wall_time = 0.0
        self.busy = False

        # 3D 语义场景图存储：[{id, label, x, y, z, count, score}]
        self.objects = []
        self.next_id = 0

        # 订阅相机内参 + 同步订阅 RGB 与 Depth
        self.create_subscription(CameraInfo, "/camera/camera_info", self.info_cb, 10)
        self.rgb_sub = message_filters.Subscriber(self, Image, "/camera/image_raw")
        self.depth_sub = message_filters.Subscriber(
            self, Image, "/camera/depth/image_raw"
        )
        self.sync = message_filters.ApproximateTimeSynchronizer(
            [self.rgb_sub, self.depth_sub], queue_size=10, slop=0.1
        )
        self.sync.registerCallback(self.rgbd_cb)

        # 发布给 RViz2 和下游 VLN Planner
        self.marker_pub = self.create_publisher(
            MarkerArray, "/semantic_map/markers", 10
        )
        self.graph_pub = self.create_publisher(String, "/semantic_map/scene_graph", 10)

        # 新增：支持上层动态切换开放词汇词表 & 一键清空场景图
        self.create_subscription(
            String, "/semantic_map/set_classes", self.set_classes_cb, 10
        )
        self.create_subscription(String, "/semantic_map/reset", self.reset_cb, 10)

        # 订阅 OccupancyGrid 地图，方便后续做语义地图融合
        self.latest_map = None
        map_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(OccupancyGrid, '/map', self.map_cb, map_qos)

        self.get_logger().info(
            f"SemanticMapper started. Calling {self.detect_url} at "
            f"{1.0 / self.process_interval:.1f} Hz."
        )

    def info_cb(self, msg: CameraInfo):
        if self.fx is None:
            self.fx = msg.k[0]
            self.fy = msg.k[4]
            self.cx = msg.k[2]
            self.cy = msg.k[5]
            self.get_logger().info(
                f"Got CameraInfo: fx={self.fx:.1f}, fy={self.fy:.1f}, "
                f"cx={self.cx:.1f}, cy={self.cy:.1f}"
            )

    def map_cb(self, msg: OccupancyGrid):
        self.latest_map = msg

    def is_occluded_by_wall(self, x0: float, y0: float, x1: float, y1: float) -> bool:
        """射线穿墙/穿窗检测：若相机到投影点之间连续撞到 /map 实心障碍，丢弃该穿墙误投影"""
        m = self.latest_map
        if m is None:
            return False
        res = m.info.resolution
        ox, oy = m.info.origin.position.x, m.info.origin.position.y
        w, h = m.info.width, m.info.height
        dist = math.hypot(x1 - x0, y1 - y0)
        if dist < 0.6:
            return False

        steps = max(4, int(dist / (res * 0.5)))
        consec_occ = 0
        # 只查路径 15% ~ 82% 中段，避开机器人自身边缘和目标物体自身表面
        for k in range(int(steps * 0.15), int(steps * 0.82)):
            t = k / float(steps)
            wx = x0 + t * (x1 - x0)
            wy = y0 + t * (y1 - y0)
            gx = int((wx - ox) / res)
            gy = int((wy - oy) / res)
            if 0 <= gx < w and 0 <= gy < h:
                val = m.data[gy * w + gx]
                if val >= 50:
                    consec_occ += 1
                    if consec_occ >= 2:  # 连续 2 格实心墙，确认穿墙/穿窗
                        return True
                else:
                    consec_occ = 0
        return False

    def set_classes_cb(self, msg: String):
        new_cls = msg.data.strip()
        if new_cls and new_cls != self.classes_str:
            self.classes_str = new_cls
            self.get_logger().info(f'Updated open-vocabulary classes -> [{self.classes_str}]')

    def reset_cb(self, _msg: String):
        self.objects = []
        self.next_id = 0
        ma = MarkerArray()
        clear_m = Marker()
        clear_m.action = Marker.DELETEALL
        ma.markers.append(clear_m)
        self.marker_pub.publish(ma)
        empty_msg = String()
        empty_msg.data = json.dumps({'objects': []})
        self.graph_pub.publish(empty_msg)
        self.get_logger().info('Semantic map RESET!')

    def rgbd_cb(self, rgb_msg: Image, depth_msg: Image):
        if self.fx is None or self.busy:
            return

        now = time.time()
        if now - self.last_process_wall_time < self.process_interval:
            return

        # 1. 收到帧的瞬间立刻锁定 TF 位姿，避免 HTTP 推理期间小车移动造成偏移
        cam_frame = rgb_msg.header.frame_id
        try:
            transform = self.tf_buffer.lookup_transform(
                "map", cam_frame, rgb_msg.header.stamp, timeout=Duration(seconds=0.15)
            )
        except Exception:
            try:
                transform = self.tf_buffer.lookup_transform(
                    "map", cam_frame, rclpy.time.Time(), timeout=Duration(seconds=0.15)
                )
            except Exception as e:
                self.get_logger().warn(f"TF lookup map<-{cam_frame} failed: {e}")
                return

        self.busy = True
        self.last_process_wall_time = now
        try:
            bgr = self.bridge.imgmsg_to_cv2(rgb_msg, desired_encoding="bgr8")
            depth = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding="passthrough")
            if depth.dtype == np.uint16:
                depth = depth.astype(np.float32) / 1000.0  # 兼容真机 16UC1 毫米深度

            ok, jpg = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if not ok:
                return

            # 2. 调用独立 Conda 环境中的 YOLO-World 感知微服务
            t0 = time.time()
            resp = requests.post(
                self.detect_url,
                files={"image": ("frame.jpg", jpg.tobytes(), "image/jpeg")},
                data={"classes": self.classes_str, "conf": str(self.conf)},
                timeout=2.0,
            )
            resp.raise_for_status()
            detections = resp.json().get("detections", [])
            latency_ms = (time.time() - t0) * 1000.0

            # 3. 2D 框中心区域中值深度 -> 相机 3D -> map 世界坐标 -> 融合进场景图
            h, w = depth.shape[:2]
            updated = False
            for det in detections:
                x1, y1, x2, y2 = det["bbox"]
                label = det["label"]
                score = float(det["score"])

                # 取检测框内缩 25% 的中心区域，过滤边缘背景深度
                bw, bh = x2 - x1, y2 - y1
                cx1 = max(0, int(x1 + 0.25 * bw))
                cx2 = min(w, int(x2 - 0.25 * bw))
                cy1 = max(0, int(y1 + 0.25 * bh))
                cy2 = min(h, int(y2 - 0.25 * bh))
                if cx2 <= cx1 or cy2 <= cy1:
                    continue

                patch = depth[cy1:cy2, cx1:cx2]
                valid = patch[np.isfinite(patch) & (patch > 0.2) & (patch < 5.5)]
                if valid.size < 10:
                    continue

                z = float(np.median(valid))
                u = 0.5 * (x1 + x2)
                v = 0.5 * (y1 + y2)
                X = (u - self.cx) * z / self.fx
                Y = (v - self.cy) * z / self.fy

                pt_cam = PointStamped()
                pt_cam.header = rgb_msg.header
                pt_cam.point.x = float(X)
                pt_cam.point.y = float(Y)
                pt_cam.point.z = float(z)

                pt_map = do_transform_point(pt_cam, transform)
                cam_x, cam_y = transform.transform.translation.x, transform.transform.translation.y
                if self.is_occluded_by_wall(cam_x, cam_y, pt_map.point.x, pt_map.point.y):
                    continue
                self.update_scene_graph(
                    label, pt_map.point.x, pt_map.point.y, pt_map.point.z, score
                )
                updated = True

            if updated or self.objects:
                self.publish_outputs()
            if detections:
                self.get_logger().info(
                    f"Detected {len(detections)} objs in {latency_ms:.1f}ms | "
                    f"Total 3D map objs: {len(self.objects)}"
                )
        except Exception as e:
            self.get_logger().warn(f"Detection/projection error: {e}")
        finally:
            self.busy = False

    def update_scene_graph(
        self, label: str, x: float, y: float, z: float, score: float
    ):
        best_obj = None
        best_dist = self.merge_distance
        for obj in self.objects:
            if obj["label"] != label:
                continue
            dist = math.hypot(obj["x"] - x, obj["y"] - y)
            if dist < best_dist:
                best_dist = dist
                best_obj = obj

        if best_obj is not None:
            n = best_obj["count"]
            best_obj["x"] = (best_obj["x"] * n + x) / (n + 1)
            best_obj["y"] = (best_obj["y"] * n + y) / (n + 1)
            best_obj["z"] = (best_obj["z"] * n + z) / (n + 1)
            best_obj["count"] = n + 1
            best_obj["score"] = max(best_obj["score"], score)
        else:
            self.objects.append(
                {
                    "id": self.next_id,
                    "label": label,
                    "x": round(x, 3),
                    "y": round(y, 3),
                    "z": round(z, 3),
                    "count": 1,
                    "score": round(score, 3),
                }
            )
            self.next_id += 1

    def publish_outputs(self):
        # 1. 发布 JSON 场景图给上层 VLN Planner
        graph_msg = String()
        graph_msg.data = json.dumps({"objects": self.objects}, ensure_ascii=False)
        self.graph_pub.publish(graph_msg)

        # 2. 发布 RViz2 3D MarkerArray
        ma = MarkerArray()
        stamp = self.get_clock().now().to_msg()
        for obj in self.objects:
            # 3D 立方体
            cube = Marker()
            cube.header.frame_id = "map"
            cube.header.stamp = stamp
            cube.ns = "semantic_boxes"
            cube.id = obj["id"]
            cube.type = Marker.CUBE
            cube.action = Marker.ADD
            cube.pose.position.x = float(obj["x"])
            cube.pose.position.y = float(obj["y"])
            cube.pose.position.z = max(0.25, float(obj["z"]))
            cube.pose.orientation.w = 1.0
            cube.scale.x = cube.scale.y = cube.scale.z = 0.45
            cube.color.r = 0.1
            cube.color.g = 0.85
            cube.color.b = 0.3
            cube.color.a = 0.55
            ma.markers.append(cube)

            # 悬浮文字标签
            text = Marker()
            text.header.frame_id = "map"
            text.header.stamp = stamp
            text.ns = "semantic_labels"
            text.id = obj["id"] + 10000
            text.type = Marker.TEXT_VIEW_FACING
            text.action = Marker.ADD
            text.pose.position.x = float(obj["x"])
            text.pose.position.y = float(obj["y"])
            text.pose.position.z = max(0.25, float(obj["z"])) + 0.45
            text.scale.z = 0.28
            text.color.r = text.color.g = text.color.b = text.color.a = 1.0
            text.text = f"{obj['label']}_{obj['id']} (n={obj['count']})"
            ma.markers.append(text)

        self.marker_pub.publish(ma)


def main():
    rclpy.init()
    node = SemanticMapperNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
