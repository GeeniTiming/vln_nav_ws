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
from geometry_msgs.msg import PoseStamped, Twist
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import Image
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import Marker

# vLLM 严格 JSON Schema 定义（P0-1：XGrammar 强制解码，100% 杜绝字段缺失或格式错误）
TASK_PARSE_SCHEMA = {
    "type": "object",
    "properties": {
        "target_labels": {
            "type": "array",
            "items": {"type": "string"},
        },
        "context_labels": {
            "type": "array",
            "items": {"type": "string"},
        },
        "min_context_count": {"type": "integer"},
    },
    "required": ["target_labels", "context_labels", "min_context_count"],
    "additionalProperties": False,
}

FRONTIER_CHOICE_SCHEMA = {
    "type": "object",
    "properties": {
        "thought": {"type": "string"},
        "frontier_id": {"type": "integer"},
    },
    "required": ["thought", "frontier_id"],
    "additionalProperties": False,
}

VERIFY_JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string"},
        "match": {"type": "boolean"},
    },
    "required": ["reason", "match"],
    "additionalProperties": False,
}

VISUAL_GUIDE_SCHEMA = {
    'type': 'object',
    'properties': {
        'reason': {'type': 'string'},
        'seen_target_in_view': {'type': 'boolean'},
        'horizontal_pos': {
            'type': 'string',
            'enum': ['left', 'center', 'right', 'none'],
        },
    },
    'required': ['reason', 'seen_target_in_view', 'horizontal_pos'],
    'additionalProperties': False,
}


class VLNPlannerNode(Node):
    def __init__(self):
        super().__init__("vln_planner")

        self.declare_parameter("vlm_url", "http://127.0.0.1:8080/v1/chat/completions")
        self.declare_parameter("vlm_model", "Qwen/Qwen2.5-VL-3B-Instruct-AWQ")
        self.declare_parameter("min_obs_count", 2)
        self.declare_parameter("max_steps", 20)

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
        self.set_classes_pub = self.create_publisher(
            String, "/semantic_map/set_classes", 10
        )
        self.cmd_vel_pub = self.create_publisher(Twist, "/cmd_vel", 10)

        self.get_logger().info(
            f"VLNPlanner P0 (Neuro-Symbolic + Strict Schema) ready (model={self.vlm_model})."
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

    # -------------------- 通用 vLLM 严格 Schema 调用封装 --------------------
    def call_vlm_schema(
        self, messages, schema_name: str, schema: dict, max_tokens: int = 160
    ):
        t0 = time.time()
        resp = requests.post(
            self.vlm_url,
            json={
                "model": self.vlm_model,
                "messages": messages,
                "temperature": 0.0,
                "max_tokens": max_tokens,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema_name,
                        "strict": True,
                        "schema": schema,
                    },
                },
            },
            timeout=30.0,
        )
        if not resp.ok:
            self.get_logger().error(f"vLLM HTTP {resp.status_code}: {resp.text}")
            resp.raise_for_status()
        raw = resp.json()["choices"][0]["message"]["content"].strip()
        latency_ms = (time.time() - t0) * 1000.0
        return json.loads(raw), latency_ms

    # -------------------- P0-2 Step A：指令语义解析 + 动态下发开放词汇 --------------------
    def parse_instruction(self, instruction: str):
        prompt = (
            "Extract simple English furniture/object nouns for YOLO-World detection.\n"
            f'Instruction: "{instruction}"\n\n'
            "STRICT Rules:\n"
            "1. target_labels: 1 to 2 simple physical object nouns WITHOUT colors and WITHOUT room names "
            '(e.g. for "去客厅白色沙发旁边" -> ["sofa", "couch"]; '
            'for "带四把椅子的长方形餐桌" -> ["dining table", "table"]; '
            'for "去厨房冰箱旁边" -> ["refrigerator"]). '
            'NEVER put "living room", "bedroom", "kitchen", or color words like "white" into target_labels!\n'
            "2. context_labels: 0 to 2 simple nouns of surrounding objects WITHOUT colors "
            '(e.g. ["chair"] for dining table, ["coffee table", "tv"] for sofa, [] if none).\n'
            '3. min_context_count: integer count explicitly requested (e.g. 4 for "4 chairs", 0 if no count mentioned).\n'
        )
        spec, ms = self.call_vlm_schema(
            [{"role": "user", "content": prompt}],
            "task_parse",
            TASK_PARSE_SCHEMA,
            max_tokens=160,
        )
        room_words = {
            "living room",
            "bedroom",
            "kitchen",
            "bathroom",
            "balcony",
            "room",
            "hallway",
        }
        color_words = (
            "white ",
            "black ",
            "blue ",
            "red ",
            "gray ",
            "grey ",
            "brown ",
            "orange ",
            "green ",
            "wooden ",
        )

        def clean_labels(raw_list):
            out = []
            for s in raw_list:
                s = s.strip().lower()
                for cw in color_words:
                    if s.startswith(cw):
                        s = s[len(cw) :].strip()
                if s and s not in room_words and s not in out:
                    out.append(s)
            return out

        target_labels = clean_labels(spec.get("target_labels", []))
        context_labels = clean_labels(spec.get("context_labels", []))
        if not target_labels and context_labels:
            target_labels = [context_labels.pop(0)]
        min_ctx = max(0, int(spec.get("min_context_count", 0)))

        landmarks = ["sofa", "bed", "refrigerator", "dining table", "door"]
        vocab = []
        for lbl in target_labels + context_labels + landmarks:
            if lbl not in vocab:
                vocab.append(lbl)

        cls_msg = String()
        cls_msg.data = ",".join(vocab)
        self.set_classes_pub.publish(cls_msg)

        parsed = {
            "target_labels": target_labels,
            "context_labels": context_labels,
            "min_context_count": min_ctx,
        }
        self.get_logger().info(
            f"Task Parsed ({ms:.0f}ms): {parsed} | Vocab={cls_msg.data}"
        )
        return parsed

    # -------------------- P0-2 Step B：神经符号确定性候选打分 --------------------
    @staticmethod
    def _label_matches(obj_label: str, label_list):
        ol = obj_label.lower().strip()
        for t in label_list:
            if ol == t or t in ol or ol in t:
                return True
        return False

    def rank_candidates(self, objects, rx, ry, task_spec, has_frontiers: bool):
        target_labels = task_spec["target_labels"]
        context_labels = task_spec["context_labels"]
        min_ctx = task_spec["min_context_count"]

        scored = []
        for o in objects:
            if not self._label_matches(o["label"], target_labels):
                continue
            # 统计 2.2m 内的上下文邻居数（例如餐桌周围围着几把椅子）
            ctx_hits = 0
            for other in objects:
                if other["id"] == o["id"]:
                    continue
                if self._label_matches(other["label"], context_labels):
                    if math.hypot(other["x"] - o["x"], other["y"] - o["y"]) <= 2.2:
                        ctx_hits += 1

            # 如果指令明确要求多个周围物体（如 4 把椅子），但当前候选周围 0 个椅子且还有未知区域，先跳过继续探索
            if min_ctx >= 2 and ctx_hits == 0 and has_frontiers:
                continue

            dist = math.hypot(o["x"] - rx, o["y"] - ry)
            obs_bonus = min(o.get("count", 1), 10) * 0.1
            score = 1.0 + 1.5 * ctx_hits + obs_bonus - 0.05 * dist
            scored.append((score, ctx_hits, dist, o))

        scored.sort(key=lambda x: x[0], reverse=True)
        # 兜底：若目标本身(如纯白餐桌)因低对比度漏检，但周围上下文物体(如 >=3 把椅子)已聚成簇，直接用质心当候选！
        if not scored and min_ctx >= 3 and context_labels:
            ctx_objs = [o for o in objects if self._label_matches(o['label'], context_labels)]
            for o in ctx_objs:
                group = [c for c in ctx_objs if math.hypot(c['x'] - o['x'], c['y'] - o['y']) <= 2.2]
                if len(group) >= 3:
                    mx = sum(c['x'] for c in group) / len(group)
                    my = sum(c['y'] for c in group) / len(group)
                    dist = math.hypot(mx - rx, my - ry)
                    virtual_obj = {
                        'id': o['id'],
                        'label': f"{target_labels[0]}_cluster",
                        'x': round(mx, 2),
                        'y': round(my, 2),
                        'count': len(group),
                    }
                    scored.append((1.0 + 1.5 * len(group) - 0.05 * dist, len(group), dist, virtual_obj))
                    break

        scored.sort(key=lambda x: x[0], reverse=True)
        return scored

    # -------------------- 定位、安全停靠点与连通域前沿提取 --------------------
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
        return int((x - ox) / res), int((y - oy) / res)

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
        return grid[gy, gx] == 0 and np.all(patch < 50)

    def find_safe_standoff_pose(self, tx, ty, rx, ry, map_msg):
        if map_msg is None:
            return tx, ty, math.atan2(ty - ry, tx - rx)
        w, h = map_msg.info.width, map_msg.info.height
        grid = np.array(map_msg.data, dtype=np.int8).reshape((h, w))

        best = None
        best_dist = float("inf")
        for radius in (1.95, 2.25, 1.65, 1.35):
            for k in range(16):
                ang = 2.0 * math.pi * k / 16.0
                cx = tx + radius * math.cos(ang)
                cy = ty + radius * math.sin(ang)
                gx, gy = self.world_to_grid(cx, cy, map_msg)
                if self.is_cell_safe(grid, gx, gy, margin_cells=4):
                    d = math.hypot(cx - rx, cy - ry)
                    if d < best_dist:
                        best_dist = d
                        best = (cx, cy, math.atan2(ty - cy, tx - cx))
            if best is not None:
                return best

        for alpha in np.linspace(0.2, 0.85, 20):
            cx = tx + alpha * (rx - tx)
            cy = ty + alpha * (ry - ty)
            gx, gy = self.world_to_grid(cx, cy, map_msg)
            if self.is_cell_safe(grid, gx, gy, margin_cells=3):
                return cx, cy, math.atan2(ty - cy, tx - cx)
        return None

    @staticmethod
    def relative_direction(rx, ry, ryaw, tx, ty) -> str:
        ang = math.atan2(ty - ry, tx - rx)
        diff = (ang - ryaw + math.pi) % (2.0 * math.pi) - math.pi
        deg = math.degrees(diff)
        if abs(deg) <= 30:
            return "ahead"
        if 30 < deg <= 75:
            return "front-left"
        if -75 <= deg < -30:
            return "front-right"
        if 75 < deg <= 135:
            return "left"
        if -135 <= deg < -75:
            return "right"
        return "behind"

    def extract_frontiers(
        self, map_msg, rx, ry, ryaw, all_objs, visited_frontiers, max_frontiers=5
    ):
        if map_msg is None:
            return []
        w, h = map_msg.info.width, map_msg.info.height
        grid = np.array(map_msg.data, dtype=np.int8).reshape((h, w))

        free = grid == 0
        unknown = grid == -1
        occ = (grid >= 50).astype(np.uint8)
        # 11x11 (离墙 25cm)：既大于小车半径(22cm)不碰墙，又绝不会把 0.9m 门洞抹掉！
        occ_dilated = cv2.dilate(occ, np.ones((11, 11), np.uint8))

        # 关键新增：从机器人当前格做自由空间连通域检查，彻底过滤掉红箭头那种“断连不可达”的激光细缝！
        navigable = (free & (occ_dilated == 0)).astype(np.uint8)
        _, nav_labels = cv2.connectedComponents(navigable, connectivity=4)
        rgx, rgy = self.world_to_grid(rx, ry, map_msg)
        if 0 <= rgx < w and 0 <= rgy < h and nav_labels[rgy, rgx] > 0:
            reachable_mask = nav_labels == nav_labels[rgy, rgx]
        else:
            reachable_mask = free & (occ_dilated == 0)

        adj_unknown = (
            np.roll(unknown, 1, axis=0)
            | np.roll(unknown, -1, axis=0)
            | np.roll(unknown, 1, axis=1)
            | np.roll(unknown, -1, axis=1)
        )
        frontier_mask = (reachable_mask & adj_unknown).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            frontier_mask, connectivity=8
        )

        clusters = []
        for i in range(1, num_labels):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < 5:  # 保留 0.85m 窄门洞中间剩下的 5~8 个有效中心像素
                continue
            ys, xs = np.where(labels == i)
            step = max(1, len(xs) // 40)
            sub_pts = []
            for gx, gy in zip(xs[::step], ys[::step]):
                wx, wy = self.grid_to_world(int(gx), int(gy), map_msg)
                if all(math.hypot(wx - px, wy - py) >= 1.8 for px, py in sub_pts):
                    sub_pts.append((wx, wy))

            for wx, wy in sub_pts:
                d_robot = math.hypot(wx - rx, wy - ry)
                if d_robot < 0.5:
                    continue
                if any(
                    math.hypot(wx - vx, wy - vy) < 0.75 for vx, vy in visited_frontiers
                ):
                    continue
                clusters.append((area, d_robot, wx, wy))

        if clusters:
            max_area = max(t[0] for t in clusters)
            if max_area >= 40:
                clusters = [t for t in clusters if t[0] >= 15]

        # 经典 Next-Best-View 信息增益排序：优先“大开口 + 顺路”，绝不倒退 8 米钻小缝
        clusters.sort(key=lambda t: min(t[0], 120) / (1.0 + 1.0 * t[1]), reverse=True)

        selected = []
        for area, d_robot, wx, wy in clusters:
            if all(math.hypot(wx - sx, wy - sy) > 1.4 for _, _, sx, sy in selected):
                selected.append((area, d_robot, wx, wy))
                if len(selected) >= max_frontiers:
                    break

        enriched = []
        for idx, (area, d_robot, wx, wy) in enumerate(selected):
            near_lbls = sorted(
                {
                    o["label"]
                    for o in all_objs
                    if math.hypot(o["x"] - wx, o["y"] - wy) <= 3.0
                }
            )[:4]
            item = {
                "frontier_id": idx,
                "x": round(wx, 2),
                "y": round(wy, 2),
                "dir": self.relative_direction(rx, ry, ryaw, wx, wy),
                "dist_m": round(d_robot, 2),
                "open_size": area,
            }
            if near_lbls:
                item["near_landmarks"] = near_lbls
            enriched.append(item)
        return enriched

    # -------------------- 语义前沿选择（vLLM 严格 Schema） --------------------
    def choose_frontier_vlm(self, instruction: str, frontiers, bgr_img):
        if len(frontiers) == 1:
            return frontiers[0]

        small = cv2.resize(bgr_img, (320, 240))
        ok, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        img_b64 = base64.b64encode(buf.tobytes()).decode("utf-8") if ok else None

        prompt = (
            "You are selecting the best unexplored frontier for a home robot to find a target.\n"
            f'User instruction: "{instruction}"\n'
            f"Candidate Frontiers (sorted by open_size): {json.dumps(frontiers, ensure_ascii=False)}\n\n"
            "Pick the frontier_id most likely to lead to the target room/object "
            "(prefer larger open_size and relevant near_landmarks like refrigerator/kitchen for a dining table, "
            "avoid going back to a bed/bedroom when looking for kitchen/living room furniture)."
        )
        content = [{"type": "text", "text": prompt}]
        if img_b64:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"},
                }
            )

        res, ms = self.call_vlm_schema(
            [{"role": "user", "content": content}],
            "frontier_choice",
            FRONTIER_CHOICE_SCHEMA,
            max_tokens=200,
        )
        fid = res.get("frontier_id", 0)
        self.get_logger().info(f"Frontier VLM ({ms:.0f}ms): {res}")
        return next((f for f in frontiers if f["frontier_id"] == fid), frontiers[0])

    # -------------------- 两步盲核验（P0-1：严格 Schema 强制 reason + match） --------------------
    def rotate_in_place(self, angle_rad: float, angular_speed: float = 0.55):
        """原地平滑微转指定角度（正=左转，负=右转），用于主动多视角核验"""
        duration = abs(angle_rad) / angular_speed
        cmd = Twist()
        cmd.angular.z = angular_speed if angle_rad >= 0 else -angular_speed
        t_end = time.time() + duration
        while time.time() < t_end:
            self.cmd_vel_pub.publish(cmd)
            time.sleep(0.05)
        stop = Twist()
        for _ in range(4):
            self.cmd_vel_pub.publish(stop)
            time.sleep(0.05)

    def active_verify_arrival(self, instruction: str, task_spec: dict) -> bool:
        """P1-2 主动感知核验：依次检查 0° -> +25°(左) -> -25°(右) 三个视角，防桌腿遮挡误杀真目标"""
        angles = [
            ('center 0°', 0.0),
            ('left +25°', math.radians(25.0)),
            ('right -25°', math.radians(-50.0)),  # 从 +25° 往右转 50° 到达 -25°
        ]
        for view_name, delta_rad in angles:
            if abs(delta_rad) > 1e-3:
                self.get_logger().info(f'Active Look-Around: rotating to {view_name}...')
                self.rotate_in_place(delta_rad)
            time.sleep(0.5)  # 等画面静止清晰
            with self.lock:
                img = None if self.latest_bgr is None else self.latest_bgr.copy()
            if img is not None and self.verify_arrival(instruction, img, task_spec):
                return True
        # 三个角度都没过，回正 -25° -> 0°
        self.rotate_in_place(math.radians(25.0))
        return False

    def verify_arrival(self, instruction: str, bgr_img, task_spec: dict = None) -> bool:
        small = cv2.resize(bgr_img, (480, 360))
        ok, buf = cv2.imencode('.jpg', small, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            return False
        img_b64 = base64.b64encode(buf.tobytes()).decode('utf-8')

        # Step 1：盲看图（零剧透）
        t0 = time.time()
        cap_resp = requests.post(
            self.vlm_url,
            json={
                'model': self.vlm_model,
                'messages': [{
                    'role': 'user',
                    'content': [
                        {
                            'type': 'text',
                            'text': (
                                'Describe strictly and factually what furniture or objects are '
                                'clearly visible in the center of this room photo '
                                '(include object type, color, shape, and exact count of chairs if any). '
                                'Answer in ONE short sentence.'
                            ),
                        },
                        {'type': 'image_url', 'image_url': {'url': f'data:image/jpeg;base64,{img_b64}'}},
                    ],
                }],
                'temperature': 0.0,
                'max_tokens': 80,
            },
            timeout=30.0,
        )
        if not cap_resp.ok:
            self.get_logger().warn(f'Blind caption HTTP {cap_resp.status_code}: {cap_resp.text}')
            return False
        blind_caption = cap_resp.json()['choices'][0]['message']['content'].strip()

        # Step 2：通用严格 Schema 裁判（不再硬编码任何具体家具示例）
        judge_prompt = (
            f'User target: "{instruction}"\n'
            f'Observed caption: "{blind_caption}"\n\n'
            'Rules:\n'
            '1. The main target furniture category requested by the user MUST be explicitly mentioned '
            'in the Observed caption (do NOT confuse chair/sofa/bed/table/stove).\n'
            '2. If a color is requested (e.g. white), it must not contradict the caption (e.g. orange != white).\n'
            '3. If a count >= 3 is requested (e.g. 4 chairs), seeing +/-1 due to occlusion is OK, '
            'but 1 or 2 items does NOT match a request for 4.\n'
        )
        res, _ = self.call_vlm_schema(
            [{'role': 'user', 'content': judge_prompt}],
            'verify_judge',
            VERIFY_JUDGE_SCHEMA,
            max_tokens=120,
        )
        total_ms = (time.time() - t0) * 1000.0
        matched = bool(res.get('match', False))

        # Step 3：神经符号数量硬校验（彻底拦截 3B 把 "an orange chair" 幻觉成 "four chairs"！）
        min_ctx = (task_spec or {}).get('min_context_count', 0)
        if matched and min_ctx >= 3:
            cap_low = blind_caption.lower()
            plural_ok_tokens = ('three', 'four', 'five', 'six', '3', '4', '5', '6', 'several', 'multiple', 'many')
            if not any(tok in cap_low for tok in plural_ok_tokens):
                matched = False
                res['match'] = False
                res['reason'] = f'Neuro-Symbolic Guard rejected: required count>={min_ctx}, caption lacks plural >=3.'

        self.get_logger().info(
            f'Blind Verify ({total_ms:.0f}ms) | Caption="{blind_caption}" | Judge={res}'
        )
        return matched
    # -------------------- Nav2 执行与 RViz Marker --------------------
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

    def navigate_to_pose(self, x, y, yaw, timeout_sec=60.0) -> bool:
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

    # -------------------- 主循环：神经符号规划 --------------------
    def run_vln_loop(self, instruction: str):
        self.get_logger().info(f'=== Start VLN Task (P0): "{instruction}" ===')
        visited_frontiers = []
        recent_frontiers = []
        failed_obj_ids = set()
        unmapped_attempts = {}
        try:
            # Step 0：一次解析指令并动态更新 YOLO-World 词表
            try:
                task_spec = self.parse_instruction(instruction)
            except Exception as e:
                self.get_logger().error(f"Failed to parse instruction: {e}")
                return

            time.sleep(0.8)  # 给 semantic_mapper 一点时间用新词表扫一帧

            for step in range(1, self.max_steps + 1):
                pose = self.get_robot_pose()
                if pose is None:
                    break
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

                frontiers = self.extract_frontiers(
                    map_msg,
                    rx,
                    ry,
                    ryaw,
                    stable_objs,
                    visited_frontiers + recent_frontiers[-2:],
                )

                # Step 1：神经符号确定性打分筛选目标候选（若稳定物体里没有，放宽到 count>=1）
                ranked = self.rank_candidates(
                    stable_objs, rx, ry, task_spec, has_frontiers=bool(frontiers)
                )
                if not ranked and not frontiers:
                    loose_objs = [o for o in all_objs if o["id"] not in failed_obj_ids]
                    ranked = self.rank_candidates(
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

                # Step 1.5：优先视觉直觉引导！如果眼前画面里已经直接看到目标，先沿视觉射线笔直靠近！
                has_strong_cand = bool(
                    ranked and (
                        task_spec['min_context_count'] < 2
                        or ranked[0][1] >= max(2, task_spec['min_context_count'] - 1)
                    )
                )
                if not has_strong_cand:
                    try:
                        vg = self.check_visual_guidance(instruction, bgr_img)
                    except Exception as e:
                        self.get_logger().warn(f'Visual guidance error: {e}')
                        vg = {'seen_target_in_view': False, 'horizontal_pos': 'none'}

                    pos_key = vg.get('horizontal_pos', 'none')
                    if vg.get('seen_target_in_view') and pos_key in ('left', 'center', 'right'):
                        offset = {'left': 0.35, 'center': 0.0, 'right': -0.35}[pos_key]
                        ray_yaw = ryaw + offset
                        ray_pose = self.find_waypoint_along_ray(rx, ry, ray_yaw, map_msg, max_dist=2.6)
                        if ray_pose is not None:
                            gx, gy, gyaw = ray_pose
                            self.get_logger().info(
                                f'Visual Target Spotted ({pos_key})! Advancing along visual ray -> ({gx:.2f}, {gy:.2f})'
                            )
                            self.publish_goal_marker(gx, gy, gyaw, is_object=True)
                            self.navigate_to_pose(gx, gy, gyaw, timeout_sec=45.0)
                            time.sleep(0.6)
                            continue

                # Step 2：有高分候选 -> 抵近停靠并盲核验
                if ranked:
                    score, ctx_hits, _, target = ranked[0]
                    tx, ty = target["x"], target["y"]
                    safe_pose = self.find_safe_standoff_pose(tx, ty, rx, ry, map_msg)
                    if safe_pose is not None:
                        gx, gy, gyaw = safe_pose
                        standoff_err = math.hypot(gx - tx, gy - ty)
                    else:
                        standoff_err = float("inf")

                    if safe_pose is not None and standoff_err <= 2.6:
                        self.get_logger().info(
                            f"Approaching top candidate {target['label']}_{target['id']} "
                            f"(score={score:.1f}, ctx={ctx_hits}) -> Standoff ({gx:.2f}, {gy:.2f}, err={standoff_err:.2f}m)"
                        )
                        self.publish_goal_marker(gx, gy, gyaw, is_object=True)
                        ok = self.navigate_to_pose(gx, gy, gyaw, timeout_sec=60.0)
                        if ok:
                            cur = self.get_robot_pose()
                            final_dist = (
                                math.hypot(cur[0] - tx, cur[1] - ty) if cur else 99.0
                            )
                            if final_dist <= 2.6:
                                if self.active_verify_arrival(instruction, task_spec):
                                    self.get_logger().info(
                                        f'=== VLN Task SUCCEEDED & VERIFIED! Arrived at '
                                        f'{target["label"]}_{target["id"]} (dist={final_dist:.2f}m) ==='
                                    )
                                    return
                                with self.lock:
                                    snapshot = list(self.objects)
                                self.get_logger().warn(
                                    f'Active Verify FAILED (all 3 angles) at {target["label"]}_{target["id"]}, '
                                    'blacklisting 1.5m cluster...'
                                )
                                for o in snapshot:
                                    if math.hypot(o['x'] - tx, o['y'] - ty) < 1.5:
                                        failed_obj_ids.add(o['id'])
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
                        # 候选在未知区：朝离候选最近的前沿点开过去把地图扫白
                        tid = target['id']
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
                        ok = self.navigate_to_pose(fx, fy, fyaw, timeout_sec=60.0)
                        if not ok:
                            visited_frontiers.append(
                                (fx, fy)
                            )  # 走不通的死缝(如窗帘缝)才永久拉黑！
                        self.get_logger().info(
                            f'Candidate {target["label"]}_{target["id"]} in unmapped zone; '
                            f'exploring closest frontier F{f_target["frontier_id"]} ({fx:.2f}, {fy:.2f})...'
                        )
                        self.publish_goal_marker(fx, fy, fyaw, is_object=False)
                        ok = self.navigate_to_pose(fx, fy, fyaw, timeout_sec=60.0)
                        if ok:
                            recent_frontiers.append((fx, fy))
                        else:
                            visited_frontiers.append((fx, fy))
                        time.sleep(0.8)
                        continue
                    else:
                        failed_obj_ids.add(target["id"])
                        continue

                # Step 3：暂无候选 -> 用严格 Schema VLM 结合语义地标挑选最佳探索前沿点
                if not frontiers:
                    self.get_logger().warn("No unexplored frontiers left. Task ended.")
                    return
                try:
                    # 只有当存在多个带不同地标的房间级大开口时，才让 VLM 按语义挑房间；否则直接走 NBV 最高分 F0（零幻觉！）
                    big_semantic = [
                        f for f in frontiers
                        if f['open_size'] >= 30 and f.get('near_landmarks')
                    ]
                    if len(big_semantic) >= 2:
                        try:
                            f_target = self.choose_frontier_vlm(instruction, big_semantic, bgr_img)
                        except Exception as e:
                            self.get_logger().warn(f'Frontier VLM error ({e}), falling back to F0.')
                            f_target = frontiers[0]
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
                ok = self.navigate_to_pose(fx, fy, fyaw, timeout_sec=60.0)
                if ok:
                    recent_frontiers.append((fx, fy))
                else:
                    visited_frontiers.append((fx, fy))
                time.sleep(0.8)

            self.get_logger().warn("Reached max_steps without completing task.")
        finally:
            self.task_running = False

    def check_visual_guidance(self, instruction: str, bgr_img):
        """远距视觉引导：直接看当前高清画面，判断目标是否已在视野中及左/中/右方位"""
        small = cv2.resize(bgr_img, (480, 360))
        ok, buf = cv2.imencode('.jpg', small, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            return {'seen_target_in_view': False, 'horizontal_pos': 'none'}
        img_b64 = base64.b64encode(buf.tobytes()).decode('utf-8')

        prompt = (
            'Look carefully at this robot camera image, including the middle and far background.\n'
            f'User target: "{instruction}"\n'
            'Can you ALREADY see the user target (e.g., the dining table with blue chairs, or the white sofa) '
            'somewhere in this image?\n'
            '- If YES, set seen_target_in_view=true and horizontal_pos to "left", "center", or "right" '
            'according to where the target sits in the image.\n'
            '- If NO (only seeing unrelated furniture like a single orange chair, bed, workout bench, or empty wall), '
            'set seen_target_in_view=false and horizontal_pos="none".'
        )
        res, ms = self.call_vlm_schema(
            [{
                'role': 'user',
                'content': [
                    {'type': 'text', 'text': prompt},
                    {'type': 'image_url', 'image_url': {'url': f'data:image/jpeg;base64,{img_b64}'}},
                ],
            }],
            'visual_guide',
            VISUAL_GUIDE_SCHEMA,
            max_tokens=100,
        )
        self.get_logger().info(f'Visual Guidance ({ms:.0f}ms): {res}')
        return res

    def find_waypoint_along_ray(self, rx, ry, target_yaw, map_msg, max_dist=2.6):
        """沿视觉射线方向在 /map 上找最远的安全可通行点（最多前进 max_dist 米）"""
        if map_msg is None:
            return rx + 1.5 * math.cos(target_yaw), ry + 1.5 * math.sin(target_yaw), target_yaw
        w, h = map_msg.info.width, map_msg.info.height
        grid = np.array(map_msg.data, dtype=np.int8).reshape((h, w))

        best = None
        for d in np.arange(0.7, max_dist + 0.05, 0.15):
            cx = rx + d * math.cos(target_yaw)
            cy = ry + d * math.sin(target_yaw)
            gx, gy = self.world_to_grid(cx, cy, map_msg)
            if gx < 4 or gx >= w - 4 or gy < 4 or gy >= h - 4:
                break
            if grid[gy, gx] >= 50:  # 碰到真实障碍物停止推进
                break
            if self.is_cell_safe(grid, gx, gy, margin_cells=4):
                best = (float(cx), float(cy), float(target_yaw))
        return best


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
