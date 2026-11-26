#!/usr/bin/env python3
import base64
import json
import math
import threading
import time

import cv2
import numpy as np
import rclpy
import requests
from action_msgs.msg import GoalStatus
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import Marker
from rclpy.qos import DurabilityPolicy, QoSProfile


class VLNPlannerNode(Node):
    def __init__(self):
        super().__init__("vln_planner")

        self.declare_parameter("vlm_url", "http://127.0.0.1:8080/v1/chat/completions")
        self.declare_parameter("vlm_model", "Qwen/Qwen2.5-VL-3B-Instruct-AWQ")
        self.declare_parameter("min_obs_count", 2)
        self.declare_parameter("max_steps", 15)

        self.vlm_url = self.get_parameter("vlm_url").value
        self.vlm_model = self.get_parameter("vlm_model").value
        self.min_obs_count = int(self.get_parameter("min_obs_count").value)
        self.max_steps = int(self.get_parameter("max_steps").value)

        self.bridge = CvBridge()
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.nav_client = ActionClient(self, NavigateToPose, "navigate_to_pose")

        self.lock = threading.Lock()
        self.objects = []
        self.latest_map = None
        self.latest_bgr = None
        self.task_running = False

        self.create_subscription(String, "/semantic_map/scene_graph", self.graph_cb, 10)
        map_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(OccupancyGrid, "/map", self.map_cb, map_qos)
        self.create_subscription(Image, "/camera/image_raw", self.rgb_cb, 10)
        self.create_subscription(String, "/vln/instruction", self.instruction_cb, 10)

        self.goal_marker_pub = self.create_publisher(Marker, "/vln/goal_marker", 10)
        self.get_logger().info(
            f"VLNPlanner ready (model={self.vlm_model}). "
            "Send instruction to /vln/instruction to start!"
        )

    def graph_cb(self, msg: String):
        try:
            data = json.loads(msg.data)
            with self.lock:
                self.objects = data.get("objects", [])
        except Exception:
            pass

    def map_cb(self, msg: OccupancyGrid):
        with self.lock:
            self.latest_map = msg

    def rgb_cb(self, msg: Image):
        try:
            bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            with self.lock:
                self.latest_bgr = bgr
        except Exception:
            pass

    def instruction_cb(self, msg: String):
        instruction = msg.data.strip()
        if not instruction:
            return
        if self.task_running:
            self.get_logger().warn(
                "A VLN task is already running, ignoring new instruction."
            )
            return
        self.task_running = True
        threading.Thread(
            target=self.run_vln_loop, args=(instruction,), daemon=True
        ).start()

    def get_robot_pose(self):
        try:
            tf = self.tf_buffer.lookup_transform(
                "map", "base_link", rclpy.time.Time(), timeout=Duration(seconds=0.5)
            )
            x = tf.transform.translation.x
            y = tf.transform.translation.y
            q = tf.transform.rotation
            yaw = math.atan2(
                2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
            )
            return x, y, yaw
        except Exception as e:
            self.get_logger().warn(f"Failed to get robot pose: {e}")
            return None

    def world_to_grid(self, x, y, map_msg):
        res = map_msg.info.resolution
        ox = map_msg.info.origin.position.x
        oy = map_msg.info.origin.position.y
        gx = int((x - ox) / res)
        gy = int((y - oy) / res)
        return gx, gy

    def grid_to_world(self, gx, gy, map_msg):
        res = map_msg.info.resolution
        ox = map_msg.info.origin.position.x
        oy = map_msg.info.origin.position.y
        return ox + (gx + 0.5) * res, oy + (gy + 0.5) * res

    def is_cell_safe(self, grid, gx, gy, margin_cells=4):
        h, w = grid.shape
        if (
            gx < margin_cells
            or gx >= w - margin_cells
            or gy < margin_cells
            or gy >= h - margin_cells
        ):
            return False
        patch = grid[
            gy - margin_cells : gy + margin_cells + 1,
            gx - margin_cells : gx + margin_cells + 1,
        ]
        # 只禁止障碍物(>=50)，允许周围挨着未知区(-1)
        return grid[gy, gx] == 0 and np.all(patch < 50)

    def find_safe_standoff_pose(self, tx, ty, rx, ry, map_msg):
        """围绕目标寻找离机器人最近且无碰撞的停靠点，并朝向目标"""
        if map_msg is None:
            yaw = math.atan2(ty - ry, tx - rx)
            return tx, ty, yaw

        w = map_msg.info.width
        h = map_msg.info.height
        grid = np.array(map_msg.data, dtype=np.int8).reshape((h, w))

        # 1. 优先在目标周围环形采样安全自由点
        best = None
        best_dist = float("inf")
        for radius in (0.75, 0.95, 1.2, 1.5, 1.9):
            for k in range(16):
                ang = 2.0 * math.pi * k / 16.0
                cx = tx + radius * math.cos(ang)
                cy = ty + radius * math.sin(ang)
                gx, gy = self.world_to_grid(cx, cy, map_msg)
                if self.is_cell_safe(grid, gx, gy, margin_cells=4):
                    d = math.hypot(cx - rx, cy - ry)
                    if d < best_dist:
                        best_dist = d
                        yaw = math.atan2(ty - cy, tx - cx)
                        best = (cx, cy, yaw)
            if best is not None:
                return best

        # 2. 兜底：若目标落在激光还没扫透的未知区，沿“目标->机器人”连线往回找最近安全点
        for alpha in np.linspace(0.2, 0.85, 20):
            cx = tx + alpha * (rx - tx)
            cy = ty + alpha * (ry - ty)
            gx, gy = self.world_to_grid(cx, cy, map_msg)
            if self.is_cell_safe(grid, gx, gy, margin_cells=3):
                yaw = math.atan2(ty - cy, tx - cx)
                return cx, cy, yaw
        return None

    def extract_frontiers(self, map_msg, rx, ry, visited_frontiers, max_frontiers=5):
        """从 /map 提取自由区域与未知区域的边界探索点"""
        if map_msg is None:
            return []
        w = map_msg.info.width
        h = map_msg.info.height
        grid = np.array(map_msg.data, dtype=np.int8).reshape((h, w))

        free = grid == 0
        unknown = grid == -1
        adj_unknown = (
            np.roll(unknown, 1, axis=0)
            | np.roll(unknown, -1, axis=0)
            | np.roll(unknown, 1, axis=1)
            | np.roll(unknown, -1, axis=1)
        )
        ys, xs = np.where(free & adj_unknown)
        if xs.size == 0:
            return []

        # 抽样并按距离聚类，避免密集重复点
        step = max(1, xs.size // 400)
        candidates = []
        for gx, gy in zip(xs[::step], ys[::step]):
            if not self.is_cell_safe(grid, int(gx), int(gy), margin_cells=4):
                continue
            wx, wy = self.grid_to_world(int(gx), int(gy), map_msg)
            d_robot = math.hypot(wx - rx, wy - ry)
            if d_robot < 0.8:
                continue
            if any(math.hypot(wx - vx, wy - vy) < 1.2 for vx, vy in visited_frontiers):
                continue
            candidates.append((d_robot, wx, wy))

        candidates.sort(key=lambda t: t[0])
        selected = []
        for _, wx, wy in candidates:
            if all(math.hypot(wx - sx, wy - sy) > 1.5 for sx, sy in selected):
                selected.append((wx, wy))
                if len(selected) >= max_frontiers:
                    break
        return [
            {"frontier_id": i, "x": round(x, 2), "y": round(y, 2)}
            for i, (x, y) in enumerate(selected)
        ]

    def query_vlm(self, instruction, rx, ry, objects, frontiers, bgr_img):
        """通用 OpenAI 兼容视觉接口：无缝支持 vLLM / llama.cpp / 云端 API"""
        small = cv2.resize(bgr_img, (320, 240))
        ok, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        img_b64 = base64.b64encode(buf.tobytes()).decode("utf-8") if ok else None

        # 只取观测次数最高的前 12 个物体，精简字段防止超 max_model_len
        compact_objs = [
            {
                "id": o["id"],
                "label": o["label"],
                "x": round(o["x"], 1),
                "y": round(o["y"], 1),
                "n": o.get("count", 1),
            }
            for o in sorted(objects, key=lambda x: x.get("count", 0), reverse=True)[:12]
        ]

        prompt = (
            "You are a mobile robot Vision-Language Navigation planner.\n"
            f"User instruction: {instruction}\n"
            f"Current robot position in map: x={rx:.2f}, y={ry:.2f}\n"
            f"Detected 3D Semantic Objects in map: {json.dumps(compact_objs, ensure_ascii=False)}\n"
            f"Unexplored Frontiers in map: {json.dumps(frontiers, ensure_ascii=False)}\n\n"
            "Rules:\n"
            "1. If the target object requested by the user is already in Detected 3D Semantic Objects "
            "(matching meaning in English or Chinese), choose action='goto_object' and set 'object_id'.\n"
            "2. Otherwise, choose action='explore_frontier' and pick the best 'frontier_id' to explore.\n"
            "3. Respond ONLY with a valid JSON object:\n"
            '{"thought": "brief reason", "action": "goto_object or explore_frontier", '
            '"object_id": null_or_int, "frontier_id": null_or_int}'
        )

        content = [{"type": "text", "text": prompt}]
        if img_b64:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"},
                }
            )

        t0 = time.time()
        resp = requests.post(
            self.vlm_url,
            json={
                "model": self.vlm_model,
                "messages": [{"role": "user", "content": content}],
                "temperature": 0.1,
                "max_tokens": 128,
                "response_format": {"type": "json_object"},
            },
            timeout=30.0,
        )
        if not resp.ok:
            self.get_logger().error(f"vLLM HTTP {resp.status_code}: {resp.text}")
            resp.raise_for_status()

        raw = resp.json()["choices"][0]["message"]["content"].strip()
        latency_ms = (time.time() - t0) * 1000.0
        self.get_logger().info(f"VLM ({latency_ms:.0f}ms) raw response: {raw}")

        if raw.startswith("```"):
            raw = raw.strip("`")
            if raw.startswith("json"):
                raw = raw[4:].strip()
        return json.loads(raw)

    def publish_goal_marker(self, x, y, yaw, is_object=True):
        m = Marker()
        m.header.frame_id = "map"
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns = "vln_goal"
        m.id = 0
        m.type = Marker.ARROW
        m.action = Marker.ADD
        m.pose.position.x = float(x)
        m.pose.position.y = float(y)
        m.pose.position.z = 0.2
        m.pose.orientation.z = math.sin(yaw / 2.0)
        m.pose.orientation.w = math.cos(yaw / 2.0)
        m.scale.x = 0.7
        m.scale.y = 0.15
        m.scale.z = 0.15
        m.color.r = 1.0
        m.color.g = 0.2 if is_object else 0.8
        m.color.b = 0.1
        m.color.a = 0.95
        self.goal_marker_pub.publish(m)

    def navigate_to_pose(self, x, y, yaw, timeout_sec=45.0):
        if not self.nav_client.wait_for_server(timeout_sec=5.0):
            self.get_logger().error(
                "Nav2 action server /navigate_to_pose not available!"
            )
            return False

        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = "map"
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x = float(x)
        goal.pose.pose.position.y = float(y)
        goal.pose.pose.orientation.z = math.sin(yaw / 2.0)
        goal.pose.pose.orientation.w = math.cos(yaw / 2.0)

        accepted_evt = threading.Event()
        result_evt = threading.Event()
        state = {"handle": None, "status": None}

        def goal_resp_cb(fut):
            state["handle"] = fut.result()
            accepted_evt.set()

        def result_cb(fut):
            state["status"] = fut.result().status
            result_evt.set()

        self.nav_client.send_goal_async(goal).add_done_callback(goal_resp_cb)
        if (
            not accepted_evt.wait(timeout=10.0)
            or not state["handle"]
            or not state["handle"].accepted
        ):
            self.get_logger().warn("Nav2 rejected goal.")
            return False

        state["handle"].get_result_async().add_done_callback(result_cb)
        if not result_evt.wait(timeout=timeout_sec):
            self.get_logger().warn("Nav2 goal timed out, canceling...")
            state["handle"].cancel_goal_async()
            return False

        return state["status"] == GoalStatus.STATUS_SUCCEEDED

    def run_vln_loop(self, instruction: str):
        self.get_logger().info(f'=== Start VLN Task: "{instruction}" ===')
        visited_frontiers = []
        failed_obj_ids = set()
        try:
            for step in range(1, self.max_steps + 1):
                pose = self.get_robot_pose()
                if pose is None:
                    break
                rx, ry, _ = pose

                with self.lock:
                    stable_objs = [
                        o for o in self.objects
                        if o.get('count', 0) >= self.min_obs_count
                        and o['id'] not in failed_obj_ids
                    ]
                    if not stable_objs:
                        stable_objs = [o for o in self.objects if o['id'] not in failed_obj_ids]
                    map_msg = self.latest_map
                    bgr_img = None if self.latest_bgr is None else self.latest_bgr.copy()

                if bgr_img is None or map_msg is None:
                    self.get_logger().warn('Waiting for camera image and /map...')
                    time.sleep(1.0)
                    continue

                frontiers = self.extract_frontiers(map_msg, rx, ry, visited_frontiers)
                self.get_logger().info(
                    f'[Step {step}/{self.max_steps}] Robot=({rx:.2f},{ry:.2f}), '
                    f'StableObjs={len(stable_objs)}, Frontiers={len(frontiers)}'
                )

                try:
                    decision = self.query_vlm(
                        instruction, rx, ry, stable_objs, frontiers, bgr_img
                    )
                except Exception as e:
                    self.get_logger().error(f'VLM call failed: {e}')
                    break

                action = decision.get('action')
                if action == 'goto_object':
                    obj_id = decision.get('object_id')
                    target = next((o for o in stable_objs if str(o['id']) == str(obj_id)), None)
                    if target is not None:
                        tx, ty = target['x'], target['y']
                        safe_pose = self.find_safe_standoff_pose(tx, ty, rx, ry, map_msg)

                        # 关键修复 1：如果目标在未知区导致停靠点找不到或离目标太远(>2.2m)，
                        # 不要原地死循环，而是选“离目标最近的前沿点”开过去把地图扫开！
                        if safe_pose is not None:
                            gx, gy, gyaw = safe_pose
                            standoff_err = math.hypot(gx - tx, gy - ty)
                        else:
                            standoff_err = float('inf')

                        if safe_pose is not None and standoff_err <= 2.2:
                            self.get_logger().info(
                                f"Target REACHABLE: {target['label']}_{target['id']} at "
                                f"({tx:.2f}, {ty:.2f}) -> Standoff ({gx:.2f}, {gy:.2f}, err={standoff_err:.2f}m)"
                            )
                            self.publish_goal_marker(gx, gy, gyaw, is_object=True)
                            ok = self.navigate_to_pose(gx, gy, gyaw, timeout_sec=60.0)
                            if ok:
                                # 关键修复 2：到达后核验真实距离，避免离得老远误判成功
                                cur = self.get_robot_pose()
                                final_dist = math.hypot(cur[0] - tx, cur[1] - ty) if cur else 99.0
                                if final_dist <= 2.2:
                                    self.get_logger().info(
                                        f'=== VLN Task SUCCEEDED! Arrived at '
                                        f'{target["label"]}_{target["id"]} (dist={final_dist:.2f}m) ==='
                                    )
                                    return
                                self.get_logger().info(
                                    f'Moved closer (dist={final_dist:.2f}m), continuing...'
                                )
                                continue
                            else:
                                self.get_logger().warn(
                                    f'Nav2 failed to reach {target["label"]}_{target["id"]}, adding to skip list.'
                                )
                                failed_obj_ids.add(target['id'])
                                continue
                        else:
                            # 目标在未知区：自动朝离目标最近的 Frontier 探索过去扫白地图！
                            if frontiers:
                                f_target = min(
                                    frontiers,
                                    key=lambda f: math.hypot(f['x'] - tx, f['y'] - ty),
                                )
                                fx, fy = f_target['x'], f_target['y']
                                visited_frontiers.append((fx, fy))
                                fyaw = math.atan2(ty - fy, tx - fx)
                                self.get_logger().info(
                                    f'Target {target["label"]}_{target["id"]} is in unmapped area; '
                                    f'exploring closest frontier F{f_target["frontier_id"]} '
                                    f'({fx:.2f}, {fy:.2f}) toward target...'
                                )
                                self.publish_goal_marker(fx, fy, fyaw, is_object=False)
                                self.navigate_to_pose(fx, fy, fyaw, timeout_sec=60.0)
                                time.sleep(1.0)
                                continue
                            else:
                                failed_obj_ids.add(target['id'])
                                continue

                # 默认执行 VLM 选择的前沿点探索
                if not frontiers:
                    self.get_logger().warn('No unexplored frontiers left. Task ended.')
                    return
                fid = decision.get('frontier_id', 0)
                f_target = next((f for f in frontiers if str(f['frontier_id']) == str(fid)), frontiers[0])
                fx, fy = f_target['x'], f_target['y']
                visited_frontiers.append((fx, fy))
                fyaw = math.atan2(fy - ry, fx - rx)
                self.get_logger().info(
                    f'Exploring frontier F{f_target["frontier_id"]} at ({fx:.2f}, {fy:.2f})...'
                )
                self.publish_goal_marker(fx, fy, fyaw, is_object=False)
                self.navigate_to_pose(fx, fy, fyaw, timeout_sec=60.0)
                time.sleep(1.0)

            self.get_logger().warn('Reached max_steps without completing task.')
        finally:
            self.task_running = False


def main():
    rclpy.init()
    node = VLNPlannerNode()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
