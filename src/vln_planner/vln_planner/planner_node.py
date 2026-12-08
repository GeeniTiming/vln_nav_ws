#!/usr/bin/env python3
import math
import threading
import time

import rclpy
from action_msgs.msg import GoalStatus
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped, Twist
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid
from rclpy.action import ActionClient, ActionServer, CancelResponse, GoalResponse
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.callback_groups import ReentrantCallbackGroup
from sensor_msgs.msg import Image
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import Marker
from vln_interfaces.msg import SemanticSceneGraph
from vln_interfaces.srv import SetVocab
from vln_interfaces.action import NavigateToInstruction


from vln_planner.frontier_explorer import (
    extract_frontiers,
    find_safe_standoff_pose,
    find_waypoint_along_ray,
    rank_candidates,
)
from vln_planner.vlm_client import VLMClient


class VLNPlannerNode(Node):
    """神经符号 VLN 规划调度节点（对接 C++ SemanticMapper 与 Nav2）。"""

    def __init__(self):
        super().__init__("vln_planner")

        self.declare_parameter("vlm_url", "http://127.0.0.1:8080/v1/chat/completions")
        self.declare_parameter("vlm_model", "auto")
        self.declare_parameter("vlm_timeout", 30.0)
        self.declare_parameter("min_obs_count", 2)
        self.declare_parameter("max_steps", 20)
        self.declare_parameter("rgb_topic", "/camera/image_raw")
        self.declare_parameter("cmd_vel_topic", "/cmd_vel")
        self.declare_parameter("map_topic", "/map")
        self.declare_parameter("map_frame", "map")
        self.declare_parameter("base_frame", "base_link")

        self.vlm_url = self.get_parameter("vlm_url").value
        self.vlm_model = self.get_parameter("vlm_model").value
        self.vlm_timeout = float(self.get_parameter("vlm_timeout").value)
        self.min_obs_count = int(self.get_parameter("min_obs_count").value)
        self.max_steps = int(self.get_parameter("max_steps").value)
        self.rgb_topic_ = self.get_parameter("rgb_topic").value
        self.cmd_vel_topic_ = self.get_parameter("cmd_vel_topic").value
        self.base_frame_ = self.get_parameter("base_frame").value
        self.map_topic_ = self.get_parameter("map_topic").value
        self.map_frame_ = self.get_parameter("map_frame").value

        self.vlm = VLMClient(
            vlm_url=self.vlm_url,
            vlm_model=self.vlm_model,
            vlm_timeout=self.vlm_timeout,
            logger=self.get_logger(),
        )

        self.bridge = CvBridge()
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.nav_client = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self.set_vocab_client = self.create_client(SetVocab, "/semantic_map/set_vocab")

        self.lock = threading.Lock()
        self.objects = []
        self.latest_map = None
        self.latest_bgr = None
        self.task_running = False
        self.task_lock = threading.Lock()
        self.cancel_event = threading.Event()
        self.action_cb_group = ReentrantCallbackGroup()
        self.vln_action_server = ActionServer(
            self,
            NavigateToInstruction,
            "/vln/navigate",
            execute_callback=self.execute_nav_cb,
            goal_callback=self.goal_cb,
            cancel_callback=self.cancel_cb,
            callback_group=self.action_cb_group,
        )

        graph_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.create_subscription(
            SemanticSceneGraph, "/semantic_map/scene_graph", self.graph_cb, graph_qos
        )
        map_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(OccupancyGrid, self.map_topic_, self.map_cb, map_qos)
        self.create_subscription(Image, self.rgb_topic_, self.rgb_cb, 10)
        self.create_subscription(String, "/vln/instruction", self.instruction_cb, 10)

        self.goal_marker_pub = self.create_publisher(Marker, "/vln/goal_marker", 10)
        self.cmd_vel_pub = self.create_publisher(Twist, self.cmd_vel_topic_, 10)

        self.get_logger().info(
            f"VLNPlanner ready (model={self.vlm.vlm_model or 'auto(pending)'}, typed SemanticSceneGraph + SetVocab)."
        )

    def graph_cb(self, msg: SemanticSceneGraph):
        objs = [
            {
                "id": o.id,
                "label": o.label,
                "x": o.position.x,
                "y": o.position.y,
                "z": o.position.z,
                "count": o.count,
                "score": o.score,
            }
            for o in msg.objects
        ]
        with self.lock:
            self.objects = objs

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
        with self.task_lock:
            if self.task_running:
                self.get_logger().warn(
                    "A VLN task is already running, ignoring new instruction."
                )
                return
            self.task_running = True
            self.cancel_event.clear()
        threading.Thread(
            target=self.run_vln_loop, args=(instruction,), daemon=True
        ).start()

    def _publish_feedback(self, goal_handle, step: int, state: str, detail: str):
        if goal_handle is None:
            return
        fb = NavigateToInstruction.Feedback()
        fb.current_step = int(step)
        fb.state = state
        fb.detail = detail
        goal_handle.publish_feedback(fb)

    def goal_cb(self, goal_request):
        instruction = goal_request.instruction.strip()
        if not instruction:
            self.get_logger().warn("Rejected empty VLN goal.")
            return GoalResponse.REJECT
        with self.task_lock:
            if self.task_running:
                self.get_logger().warn(
                    "A VLN task is already running, rejecting new goal."
                )
                return GoalResponse.REJECT
            self.task_running = True
            self.cancel_event.clear()
        return GoalResponse.ACCEPT

    def cancel_cb(self, goal_handle):
        self.get_logger().warn(
            "Received cancel request for VLN task -> stopping robot..."
        )
        self.cancel_event.set()
        return CancelResponse.ACCEPT

    def execute_nav_cb(self, goal_handle):
        instruction = goal_handle.request.instruction.strip()
        success, msg, steps = self.run_vln_loop(instruction, goal_handle=goal_handle)
        result = NavigateToInstruction.Result()
        result.success = bool(success)
        result.message = msg
        result.steps_taken = int(steps)
        if goal_handle.is_cancel_requested:
            goal_handle.canceled()
        elif success:
            goal_handle.succeed()
        else:
            goal_handle.abort()
        return result

    def update_mapper_vocab(self, vocab: list) -> bool:
        """通过 /semantic_map/set_vocab 标准服务动态更新 C++ 建图节点词表。"""
        if not vocab:
            return False
        if not self.set_vocab_client.wait_for_service(timeout_sec=2.0):
            self.get_logger().warn("Service /semantic_map/set_vocab unavailable!")
            return False

        req = SetVocab.Request()
        req.classes = list(vocab)
        done_evt = threading.Event()
        result_box = {"res": None, "err": None}

        def done_cb(fut):
            try:
                result_box["res"] = fut.result()
            except Exception as e:
                result_box["err"] = e
            finally:
                done_evt.set()

        self.set_vocab_client.call_async(req).add_done_callback(done_cb)
        if not done_evt.wait(timeout=2.0):
            self.get_logger().warn("Service /semantic_map/set_vocab timed out!")
            return False
        if result_box["err"] is not None:
            self.get_logger().warn(
                f"Service /semantic_map/set_vocab error: {result_box['err']}"
            )
            return False
        res = result_box["res"]
        if res is not None:
            self.get_logger().info(
                f"SetVocab -> success={res.success}, msg={res.message}"
            )
            return bool(res.success)
        return False

    def get_robot_pose(self):
        try:
            tf = self.tf_buffer.lookup_transform(
                self.map_frame_,
                self.base_frame_,
                rclpy.time.Time(),
                timeout=Duration(seconds=0.5),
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

    def rotate_in_place(self, angle_rad: float, angular_speed: float = 0.55):
        """原地平滑微转指定角度（正=左转，负=右转），用于主动多视角核验。"""
        duration = abs(angle_rad) / angular_speed
        cmd = Twist()
        cmd.angular.z = angular_speed if angle_rad >= 0 else -angular_speed
        t_end = time.time() + duration
        while time.time() < t_end and not self.cancel_event.is_set():
            self.cmd_vel_pub.publish(cmd)
            time.sleep(0.05)
        stop = Twist()
        for _ in range(4):
            self.cmd_vel_pub.publish(stop)
            time.sleep(0.05)

    def active_verify_arrival(self, instruction: str, task_spec: dict) -> bool:
        """主动感知核验：依次检查 0° -> +25° -> -25° 三个视角。"""
        angles = [
            ("center 0°", 0.0),
            ("left +25°", math.radians(25.0)),
            ("right -25°", math.radians(-50.0)),
        ]
        for view_name, delta_rad in angles:
            if self.cancel_event.is_set():
                return False
            if abs(delta_rad) > 1e-3:
                self.get_logger().info(
                    f"Active Look-Around: rotating to {view_name}..."
                )
                self.rotate_in_place(delta_rad)
            time.sleep(0.5)
            with self.lock:
                img = None if self.latest_bgr is None else self.latest_bgr.copy()
            if img is not None and self.vlm.verify_arrival(instruction, img, task_spec):
                return True
        if not self.cancel_event.is_set():
            self.rotate_in_place(math.radians(25.0))
        return False

    def publish_goal_marker(self, x, y, yaw, is_object=True):
        m = Marker()
        m.header.frame_id = self.map_frame_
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

    def navigate_to_pose(self, x, y, yaw, timeout_sec=60.0) -> bool:
        if self.cancel_event.is_set():
            return False
        if not self.nav_client.wait_for_server(timeout_sec=5.0):
            self.get_logger().error(
                "Nav2 action server /navigate_to_pose not available!"
            )
            return False

        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = self.map_frame_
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
        deadline = time.time() + timeout_sec
        while not result_evt.wait(timeout=0.1):
            if self.cancel_event.is_set():
                self.get_logger().warn(
                    "VLN task canceled -> canceling active Nav2 goal..."
                )
                state["handle"].cancel_goal_async()
                return False
            if time.time() >= deadline:
                self.get_logger().warn("Nav2 goal timed out, canceling...")
                state["handle"].cancel_goal_async()
                return False

        return state["status"] == GoalStatus.STATUS_SUCCEEDED

    def run_vln_loop(self, instruction: str, goal_handle=None):
        self.get_logger().info(f'=== Start VLN Task: "{instruction}" ===')
        visited_frontiers = []
        recent_frontiers = []
        failed_obj_ids = set()
        unmapped_attempts = {}
        try:
            # Step 0：解析指令并调用 C++ /semantic_map/set_vocab 服务更新词表
            steps_taken = 0
            try:
                self._publish_feedback(
                    goal_handle, 0, "PARSING", f'Parsing "{instruction}"'
                )
                task_spec, vocab = self.vlm.parse_instruction(instruction)
                if self.cancel_event.is_set():
                    return False, "Task canceled by user.", steps_taken
            except Exception as e:
                self.get_logger().error(f"Failed to parse instruction: {e}")
                return False, f"Failed to parse instruction: {e}", steps_taken

            self.update_mapper_vocab(vocab)
            time.sleep(0.8)

            for step in range(1, self.max_steps + 1):
                if self.cancel_event.is_set():
                    return False, "Task canceled by user.", steps_taken
                steps_taken = step
                pose = self.get_robot_pose()
                if pose is None:
                    return False, "Failed to get robot pose from TF.", steps_taken
                rx, ry, ryaw = pose

                with self.lock:
                    all_objs = list(self.objects)
                    stable_objs = [
                        o
                        for o in all_objs
                        if o.get("count", 0) >= self.min_obs_count
                        and o["id"] not in failed_obj_ids
                    ]
                    map_msg = self.latest_map
                    bgr_img = (
                        None if self.latest_bgr is None else self.latest_bgr.copy()
                    )

                if bgr_img is None or map_msg is None:
                    self.get_logger().warn("Waiting for camera image and /map...")
                    time.sleep(1.0)
                    continue

                frontiers = extract_frontiers(
                    map_msg,
                    rx,
                    ry,
                    ryaw,
                    stable_objs,
                    visited_frontiers + recent_frontiers[-2:],
                )

                # Step 1：神经符号确定性打分筛选目标候选
                ranked = rank_candidates(
                    stable_objs, rx, ry, task_spec, has_frontiers=bool(frontiers)
                )
                if not ranked and not frontiers:
                    loose_objs = [o for o in all_objs if o["id"] not in failed_obj_ids]
                    ranked = rank_candidates(
                        loose_objs, rx, ry, task_spec, has_frontiers=bool(frontiers)
                    )

                cand_summary = [
                    f"{o['label']}_{o['id']}(ctx={c},score={s:.1f})"
                    for s, c, _, o in ranked[:3]
                ]
                self.get_logger().info(
                    f"[Step {step}/{self.max_steps}] Robot=({rx:.2f},{ry:.2f}), "
                    f"Frontiers={len(frontiers)}, RankedCandidates={cand_summary}"
                )

                # Step 1.5：远距视觉射线引导
                has_strong_cand = bool(
                    ranked
                    and (
                        task_spec["min_context_count"] < 2
                        or ranked[0][1] >= max(2, task_spec["min_context_count"] - 1)
                    )
                )
                if not has_strong_cand:
                    try:
                        vg = self.vlm.check_visual_guidance(instruction, bgr_img)
                    except Exception as e:
                        self.get_logger().warn(f"Visual guidance error: {e}")
                        vg = {"seen_target_in_view": False, "horizontal_pos": "none"}

                    pos_key = vg.get("horizontal_pos", "none")
                    if vg.get("seen_target_in_view") and pos_key in (
                        "left",
                        "center",
                        "right",
                    ):
                        offset = {"left": 0.35, "center": 0.0, "right": -0.35}[pos_key]
                        ray_yaw = ryaw + offset
                        ray_pose = find_waypoint_along_ray(
                            rx, ry, ray_yaw, map_msg, max_dist=2.6
                        )
                        if ray_pose is not None:
                            gx, gy, gyaw = ray_pose
                            self._publish_feedback(
                                goal_handle,
                                step,
                                "VISUAL_GUIDE",
                                f"Advancing along visual ray ({pos_key}) -> ({gx:.2f}, {gy:.2f})",
                            )
                            self.get_logger().info(
                                f"Visual Target Spotted ({pos_key})! Advancing along visual ray -> ({gx:.2f}, {gy:.2f})"
                            )
                            self.publish_goal_marker(gx, gy, gyaw, is_object=True)
                            self.navigate_to_pose(gx, gy, gyaw, timeout_sec=45.0)
                            if self.cancel_event.is_set():
                                return False, "Task canceled by user.", steps_taken
                            time.sleep(0.6)
                            continue

                # Step 2：有高分候选 -> 抵近停靠并主动多视角核验
                if ranked:
                    score, ctx_hits, _, target = ranked[0]
                    tx, ty = target["x"], target["y"]
                    safe_pose = find_safe_standoff_pose(tx, ty, rx, ry, map_msg)
                    if safe_pose is not None:
                        gx, gy, gyaw = safe_pose
                        standoff_err = math.hypot(gx - tx, gy - ty)
                    else:
                        standoff_err = float("inf")

                    if safe_pose is not None and standoff_err <= 2.6:
                        self._publish_feedback(
                            goal_handle,
                            step,
                            "APPROACHING",
                            f"Approaching {target['label']}_{target['id']} -> ({gx:.2f}, {gy:.2f})",
                        )
                        self.get_logger().info(
                            f"Approaching top candidate {target['label']}_{target['id']} "
                            f"(score={score:.1f}, ctx={ctx_hits}) -> Standoff ({gx:.2f}, {gy:.2f}, err={standoff_err:.2f}m)"
                        )
                        self.publish_goal_marker(gx, gy, gyaw, is_object=True)
                        ok = self.navigate_to_pose(gx, gy, gyaw, timeout_sec=60.0)
                        if self.cancel_event.is_set():
                            return False, "Task canceled by user.", steps_taken
                        if ok:
                            cur = self.get_robot_pose()
                            final_dist = (
                                math.hypot(cur[0] - tx, cur[1] - ty) if cur else 99.0
                            )
                            if final_dist <= 2.6:
                                self._publish_feedback(
                                    goal_handle,
                                    step,
                                    "VERIFYING",
                                    f"Active look-around verification at {target['label']}_{target['id']}",
                                )
                                if self.active_verify_arrival(instruction, task_spec):
                                    self.get_logger().info(
                                        f"=== VLN Task SUCCEEDED & VERIFIED! Arrived at "
                                        f'{target["label"]}_{target["id"]} (dist={final_dist:.2f}m) ==='
                                    )
                                    return (
                                        True,
                                        f"Arrived at {target['label']}_{target['id']}",
                                        steps_taken,
                                    )
                                if self.cancel_event.is_set():
                                    return False, "Task canceled by user.", steps_taken
                                with self.lock:
                                    snapshot = list(self.objects)
                                self.get_logger().warn(
                                    f'Active Verify FAILED (all 3 angles) at {target["label"]}_{target["id"]}, '
                                    "blacklisting 1.5m cluster..."
                                )
                                for o in snapshot:
                                    if math.hypot(o["x"] - tx, o["y"] - ty) < 1.5:
                                        failed_obj_ids.add(o["id"])
                                continue
                            self.get_logger().info(
                                f"Moved closer (dist={final_dist:.2f}m), continuing..."
                            )
                            continue
                        else:
                            self.get_logger().warn(
                                f'Nav2 failed to reach {target["label"]}_{target["id"]}, skipping.'
                            )
                            failed_obj_ids.add(target["id"])
                            continue
                    elif frontiers:
                        tid = target["id"]
                        unmapped_attempts[tid] = unmapped_attempts.get(tid, 0) + 1
                        if unmapped_attempts[tid] > 3:
                            self.get_logger().warn(
                                f'Candidate {target["label"]}_{tid} unmapped for >3 steps, skipping!'
                            )
                            failed_obj_ids.add(tid)
                            continue
                        f_target = min(
                            frontiers,
                            key=lambda f: math.hypot(f["x"] - tx, f["y"] - ty),
                        )
                        fx, fy = f_target["x"], f_target["y"]
                        fyaw = math.atan2(ty - fy, tx - fx)
                        self.get_logger().info(
                            f'Candidate {target["label"]}_{target["id"]} in unmapped zone; '
                            f'exploring closest frontier F{f_target["frontier_id"]} ({fx:.2f}, {fy:.2f})...'
                        )
                        self.publish_goal_marker(fx, fy, fyaw, is_object=False)
                        self._publish_feedback(
                            goal_handle,
                            step,
                            "EXPLORING",
                            f"Exploring frontier F{f_target['frontier_id']} -> ({fx:.2f}, {fy:.2f})",
                        )
                        ok = self.navigate_to_pose(fx, fy, fyaw, timeout_sec=60.0)
                        if self.cancel_event.is_set():
                            return False, "Task canceled by user.", steps_taken
                        if ok:
                            recent_frontiers.append((fx, fy))
                        else:
                            visited_frontiers.append((fx, fy))
                        time.sleep(0.8)
                        continue
                    else:
                        failed_obj_ids.add(target["id"])
                        continue

                # Step 3：暂无候选 -> 用 VLM 或 NBV 选择最佳探索前沿点
                if not frontiers:
                    self.get_logger().warn("No unexplored frontiers left. Task ended.")
                    return False, "No unexplored frontiers left.", steps_taken
                try:
                    big_semantic = [
                        f
                        for f in frontiers
                        if f["open_size"] >= 30 and f.get("near_landmarks")
                    ]
                    if len(big_semantic) >= 2:
                        f_target = self.vlm.choose_frontier(
                            instruction, big_semantic, bgr_img
                        )
                    else:
                        f_target = frontiers[0]
                except Exception as e:
                    self.get_logger().warn(
                        f"Frontier VLM error ({e}), falling back to F0."
                    )
                    f_target = frontiers[0]

                fx, fy = f_target["x"], f_target["y"]
                fyaw = math.atan2(fy - ry, fx - rx)
                self.get_logger().info(
                    f'Exploring frontier F{f_target["frontier_id"]} ({f_target["dir"]}, '
                    f'open={f_target["open_size"]}, near={f_target.get("near_landmarks", [])}) '
                    f"at ({fx:.2f}, {fy:.2f})..."
                )
                self.publish_goal_marker(fx, fy, fyaw, is_object=False)
                self._publish_feedback(
                    goal_handle,
                    step,
                    "EXPLORING",
                    f"Exploring frontier F{f_target['frontier_id']} -> ({fx:.2f}, {fy:.2f})",
                )
                ok = self.navigate_to_pose(fx, fy, fyaw, timeout_sec=60.0)
                if self.cancel_event.is_set():
                    return False, "Task canceled by user.", steps_taken
                if ok:
                    recent_frontiers.append((fx, fy))
                else:
                    visited_frontiers.append((fx, fy))
                time.sleep(0.8)

            self.get_logger().warn("Reached max_steps without completing task.")
            return (
                False,
                f"Reached max_steps ({self.max_steps}) without completing task.",
                steps_taken,
            )
        finally:
            with self.task_lock:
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
