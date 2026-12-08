import base64
import json
import time

import cv2
import requests

# vLLM 严格 JSON Schema 定义（XGrammar 强制解码，100% 杜绝字段缺失或格式错误）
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
    "type": "object",
    "properties": {
        "reason": {"type": "string"},
        "seen_target_in_view": {"type": "boolean"},
        "horizontal_pos": {
            "type": "string",
            "enum": ["left", "center", "right", "none"],
        },
    },
    "required": ["reason", "seen_target_in_view", "horizontal_pos"],
    "additionalProperties": False,
}


class VLMClient:
    """纯 Python VLM 推理与指令解析客户端（不继承 ROS Node，零 DDS 耦合）。"""

    def __init__(
        self, vlm_url: str, vlm_model: str, vlm_timeout: float = 30.0, logger=None
    ):
        self.vlm_url = vlm_url
        self.auto_model = (not vlm_model) or (vlm_model.strip().lower() == "auto")
        self.vlm_model = "" if self.auto_model else vlm_model.strip()
        base_v1 = vlm_url.split("/v1/")[0] if "/v1/" in vlm_url else vlm_url.rstrip("/")
        self.models_url = f"{base_v1}/v1/models"
        self.vlm_timeout = vlm_timeout
        self.logger = logger
        self.session = requests.Session()
        if self.auto_model:
            self.resolve_model(raise_on_fail=False)
        self._info(
            f"VLMClient ready (model={self.vlm_model or 'auto(pending)'}, url={self.vlm_url})"
        )

    def resolve_model(self, raise_on_fail: bool = True):
        if self.vlm_model:
            return self.vlm_model
        try:
            resp = self.session.get(self.models_url, timeout=3.0)
            if not resp.ok:
                if raise_on_fail:
                    resp.raise_for_status()
                self._warn(f"vLLM Models HTTP {resp.status_code}: {resp.text}")
                return None
            models = resp.json().get("data", [])
            if not models:
                if raise_on_fail:
                    raise ValueError("No models available")
                self._warn("No models available")
                return None
            self.vlm_model = models[0]["id"]
            self._info(f"Resolved VLM model: {self.vlm_model}")
            return self.vlm_model
        except Exception as e:
            if not raise_on_fail:
                self._warn(f"Error resolving VLM model: {e}")
            else:
                self._error(f"Error resolving VLM model: {e}")
                raise
            return None

    def _info(self, msg: str):
        if self.logger is not None:
            self.logger.info(msg)
        else:
            print(f"[INFO] {msg}")

    def _warn(self, msg: str):
        if self.logger is not None:
            self.logger.warn(msg)
        else:
            print(f"[WARN] {msg}")

    def _error(self, msg: str):
        if self.logger is not None:
            self.logger.error(msg)
        else:
            print(f"[ERROR] {msg}")

    @staticmethod
    def _encode_bgr_b64(bgr_img, size=(480, 360), quality=85):
        if bgr_img is None:
            return None
        resized = cv2.resize(bgr_img, size)
        ok, buf = cv2.imencode(
            ".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), quality]
        )
        if not ok:
            return None
        return base64.b64encode(buf.tobytes()).decode("utf-8")

    def call_vlm_schema(
        self, messages, schema_name: str, schema: dict, max_tokens: int = 160
    ):
        """调用 vLLM OpenAI 兼容接口并强制按 XGrammar JSON Schema 输出。"""
        t0 = time.time()
        resp = self.session.post(
            self.vlm_url,
            json={
                "model": self.resolve_model(),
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
            timeout=self.vlm_timeout,
        )
        if not resp.ok:
            if resp.status_code == 404 and self.auto_model:
                self._warn(
                    "vLLM returned 404 (model switched?), re-detecting /v1/models..."
                )
                self.vlm_model = ""
                resp = self.session.post(
                    self.vlm_url,
                    json={
                        "model": self.resolve_model(),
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
                    timeout=self.vlm_timeout,
                )
            if not resp.ok:
                self._error(f"vLLM HTTP {resp.status_code}: {resp.text}")
                resp.raise_for_status()
        raw = resp.json()["choices"][0]["message"]["content"].strip()
        latency_ms = (time.time() - t0) * 1000.0
        return json.loads(raw), latency_ms

    def parse_instruction(self, instruction: str):
        """解析自然语言指令，返回 (task_spec, vocab_list)。"""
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

        parsed = {
            "target_labels": target_labels,
            "context_labels": context_labels,
            "min_context_count": min_ctx,
        }
        self._info(f"Task Parsed ({ms:.0f}ms): {parsed} | Vocab={','.join(vocab)}")
        return parsed, vocab

    def choose_frontier(self, instruction: str, frontiers, bgr_img):
        """结合当前视野画面与语义地标，由 VLM 选择最有可能通往目标的前沿点。"""
        if len(frontiers) == 1:
            return frontiers[0]

        img_b64 = self._encode_bgr_b64(bgr_img, size=(320, 240), quality=80)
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
        self._info(f"Frontier VLM ({ms:.0f}ms): {res}")
        return next((f for f in frontiers if f["frontier_id"] == fid), frontiers[0])

    def verify_arrival(self, instruction: str, bgr_img, task_spec: dict = None) -> bool:
        """两步盲描述核验 + 神经符号数量硬校验，抑制 3B 小模型迎合幻觉。"""
        img_b64 = self._encode_bgr_b64(bgr_img, size=(480, 360), quality=85)
        if not img_b64:
            return False

        # Step 1：盲看图（零剧透）
        t0 = time.time()
        cap_resp = self.session.post(
            self.vlm_url,
            json={
                "model": self.resolve_model(),
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": (
                                    "Describe strictly and factually what furniture or objects are "
                                    "clearly visible in the center of this room photo "
                                    "(include object type, color, shape, and exact count of chairs if any). "
                                    "Answer in ONE short sentence."
                                ),
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{img_b64}"
                                },
                            },
                        ],
                    }
                ],
                "temperature": 0.0,
                "max_tokens": 80,
            },
            timeout=self.vlm_timeout,
        )
        if not cap_resp.ok:
            if cap_resp.status_code == 404 and self.auto_model:
                self._warn(
                    "vLLM returned 404 (model switched?), re-detecting /v1/models..."
                )
                self.vlm_model = ""
                cap_resp = self.session.post(
                    self.vlm_url,
                    json={
                        "model": self.resolve_model(),
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "text",
                                        "text": (
                                            "Describe strictly and factually what furniture or objects are "
                                            "clearly visible in the center of this room photo "
                                            "(include object type, color, shape, and exact count of chairs if any). "
                                            "Answer in ONE short sentence."
                                        ),
                                    },
                                    {
                                        "type": "image_url",
                                        "image_url": {
                                            "url": f"data:image/jpeg;base64,{img_b64}"
                                        },
                                    },
                                ],
                            }
                        ],
                        "temperature": 0.0,
                        "max_tokens": 80,
                    },
                    timeout=self.vlm_timeout,
                )
            if not cap_resp.ok:
                self._warn(
                    f"Blind caption HTTP {cap_resp.status_code}: {cap_resp.text}"
                )
                return False
        blind_caption = cap_resp.json()["choices"][0]["message"]["content"].strip()

        # Step 2：通用严格 Schema 裁判
        judge_prompt = (
            f'User target: "{instruction}"\n'
            f'Observed caption: "{blind_caption}"\n\n'
            "Rules:\n"
            "1. The main target furniture category requested by the user MUST be explicitly mentioned "
            "in the Observed caption (do NOT confuse chair/sofa/bed/table/stove).\n"
            "2. If a color is requested (e.g. white), it must not contradict the caption (e.g. orange != white).\n"
            "3. If a count >= 3 is requested (e.g. 4 chairs), seeing +/-1 due to occlusion is OK, "
            "but 1 or 2 items does NOT match a request for 4.\n"
        )
        res, _ = self.call_vlm_schema(
            [{"role": "user", "content": judge_prompt}],
            "verify_judge",
            VERIFY_JUDGE_SCHEMA,
            max_tokens=120,
        )
        total_ms = (time.time() - t0) * 1000.0
        matched = bool(res.get("match", False))

        # Step 3：神经符号数量硬校验（拦截把单椅幻觉成多把椅子）
        min_ctx = (task_spec or {}).get("min_context_count", 0)
        if matched and min_ctx >= 3:
            cap_low = blind_caption.lower()
            plural_ok_tokens = (
                "three",
                "four",
                "five",
                "six",
                "3",
                "4",
                "5",
                "6",
                "several",
                "multiple",
                "many",
            )
            if not any(tok in cap_low for tok in plural_ok_tokens):
                matched = False
                res["match"] = False
                res["reason"] = (
                    f"Neuro-Symbolic Guard rejected: required count>={min_ctx}, "
                    "caption lacks plural >=3."
                )

        self._info(
            f'Blind Verify ({total_ms:.0f}ms) | Caption="{blind_caption}" | Judge={res}'
        )
        return matched

    def check_visual_guidance(self, instruction: str, bgr_img) -> dict:
        """远距视觉引导：直接看当前高清画面，判断目标是否已在视野中及左/中/右方位。"""
        img_b64 = self._encode_bgr_b64(bgr_img, size=(480, 360), quality=85)
        if not img_b64:
            return {"seen_target_in_view": False, "horizontal_pos": "none"}

        prompt = (
            "Look carefully at this robot camera image, including the middle and far background.\n"
            f'User target: "{instruction}"\n'
            "Can you ALREADY see the user target (e.g., the dining table with blue chairs, or the white sofa) "
            "somewhere in this image?\n"
            '- If YES, set seen_target_in_view=true and horizontal_pos to "left", "center", or "right" '
            "according to where the target sits in the image.\n"
            "- If NO (only seeing unrelated furniture like a single orange chair, bed, workout bench, or empty wall), "
            'set seen_target_in_view=false and horizontal_pos="none".'
        )
        res, ms = self.call_vlm_schema(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"},
                        },
                    ],
                }
            ],
            "visual_guide",
            VISUAL_GUIDE_SCHEMA,
            max_tokens=100,
        )
        self._info(f"Visual Guidance ({ms:.0f}ms): {res}")
        return res
