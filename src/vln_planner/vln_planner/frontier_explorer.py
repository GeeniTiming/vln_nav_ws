import math

import cv2
import numpy as np


def world_to_grid(x, y, map_msg):
    """世界坐标 (m) 转为占据栅格像素索引 (gx, gy)。"""
    res = map_msg.info.resolution
    ox = map_msg.info.origin.position.x
    oy = map_msg.info.origin.position.y
    return int((x - ox) / res), int((y - oy) / res)


def grid_to_world(gx, gy, map_msg):
    """占据栅格像素索引 (gx, gy) 转为格中心世界坐标 (m)。"""
    res = map_msg.info.resolution
    ox = map_msg.info.origin.position.x
    oy = map_msg.info.origin.position.y
    return ox + (gx + 0.5) * res, oy + (gy + 0.5) * res


def is_cell_safe(grid, gx, gy, margin_cells=4) -> bool:
    """检查目标栅格及周围安全窗口是否全部自由且无高代价障碍。"""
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


def find_safe_standoff_pose(tx, ty, rx, ry, map_msg):
    """在目标周围按优选半径环搜索安全停靠点，并让机器人朝向目标。"""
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
            gx, gy = world_to_grid(cx, cy, map_msg)
            if is_cell_safe(grid, gx, gy, margin_cells=4):
                d = math.hypot(cx - rx, cy - ry)
                if d < best_dist:
                    best_dist = d
                    best = (cx, cy, math.atan2(ty - cy, tx - cx))
        if best is not None:
            return best

    for alpha in np.linspace(0.2, 0.85, 20):
        cx = tx + alpha * (rx - tx)
        cy = ty + alpha * (ry - ty)
        gx, gy = world_to_grid(cx, cy, map_msg)
        if is_cell_safe(grid, gx, gy, margin_cells=3):
            return cx, cy, math.atan2(ty - cy, tx - cx)
    return None


def relative_direction(rx, ry, ryaw, tx, ty) -> str:
    """计算目标点相对于机器人当前朝向的方位描述。"""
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
    map_msg, rx, ry, ryaw, all_objs, visited_frontiers, max_frontiers=5
):
    """基于连通可达性洪泛 + NBV 信息增益的前沿切分提取。"""
    if map_msg is None:
        return []
    w, h = map_msg.info.width, map_msg.info.height
    grid = np.array(map_msg.data, dtype=np.int8).reshape((h, w))

    free = grid == 0
    unknown = grid == -1
    occ = (grid >= 50).astype(np.uint8)
    # 11x11 (离墙 25cm)：既大于小车半径(22cm)不碰墙，又绝不会把 0.9m 门洞抹掉
    occ_dilated = cv2.dilate(occ, np.ones((11, 11), np.uint8))

    # 从机器人当前格做自由空间连通域检查，过滤断连不可达的激光细缝
    navigable = (free & (occ_dilated == 0)).astype(np.uint8)
    _, nav_labels = cv2.connectedComponents(navigable, connectivity=4)
    rgx, rgy = world_to_grid(rx, ry, map_msg)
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
        if area < 5:  # 保留 0.85m 窄门洞中间剩下的有效像素
            continue
        ys, xs = np.where(labels == i)
        step = max(1, len(xs) // 40)
        sub_pts = []
        for gx, gy in zip(xs[::step], ys[::step]):
            wx, wy = grid_to_world(int(gx), int(gy), map_msg)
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

    # Next-Best-View 信息增益排序：优先大开口 + 顺路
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
            "dir": relative_direction(rx, ry, ryaw, wx, wy),
            "dist_m": round(d_robot, 2),
            "open_size": area,
        }
        if near_lbls:
            item["near_landmarks"] = near_lbls
        enriched.append(item)
    return enriched


def find_waypoint_along_ray(rx, ry, target_yaw, map_msg, max_dist=2.6):
    """沿视觉射线方向在 /map 上找最远的安全可通行点（最多前进 max_dist 米）。"""
    if map_msg is None:
        return (
            rx + 1.5 * math.cos(target_yaw),
            ry + 1.5 * math.sin(target_yaw),
            target_yaw,
        )
    w, h = map_msg.info.width, map_msg.info.height
    grid = np.array(map_msg.data, dtype=np.int8).reshape((h, w))

    best = None
    for d in np.arange(0.7, max_dist + 0.05, 0.15):
        cx = rx + d * math.cos(target_yaw)
        cy = ry + d * math.sin(target_yaw)
        gx, gy = world_to_grid(cx, cy, map_msg)
        if gx < 4 or gx >= w - 4 or gy < 4 or gy >= h - 4:
            break
        if grid[gy, gx] >= 50:  # 碰到真实障碍物停止推进
            break
        if is_cell_safe(grid, gx, gy, margin_cells=4):
            best = (float(cx), float(cy), float(target_yaw))
    return best


def label_matches(obj_label: str, label_list) -> bool:
    """开放词汇标签模糊匹配（子串或精确一致）。"""
    ol = obj_label.lower().strip()
    for t in label_list:
        if ol == t or t in ol or ol in t:
            return True
    return False


def rank_candidates(objects, rx, ry, task_spec, has_frontiers: bool):
    """神经符号确定性候选打分：2.2m 上下文邻居加分 + >=3 聚类质心兜底。"""
    target_labels = task_spec["target_labels"]
    context_labels = task_spec["context_labels"]
    min_ctx = task_spec["min_context_count"]

    scored = []
    for o in objects:
        if not label_matches(o["label"], target_labels):
            continue
        ctx_hits = 0
        for other in objects:
            if other["id"] == o["id"]:
                continue
            if label_matches(other["label"], context_labels):
                if math.hypot(other["x"] - o["x"], other["y"] - o["y"]) <= 2.2:
                    ctx_hits += 1

        if min_ctx >= 2 and ctx_hits == 0 and has_frontiers:
            continue

        dist = math.hypot(o["x"] - rx, o["y"] - ry)
        obs_bonus = min(o.get("count", 1), 10) * 0.1
        score = 1.0 + 1.5 * ctx_hits + obs_bonus - 0.05 * dist
        scored.append((score, ctx_hits, dist, o))

    scored.sort(key=lambda x: x[0], reverse=True)
    # 兜底：目标本身漏检但周围上下文物体 (>=3) 已聚成簇时，使用质心作为虚拟候选
    if not scored and min_ctx >= 3 and context_labels:
        ctx_objs = [o for o in objects if label_matches(o["label"], context_labels)]
        for o in ctx_objs:
            group = [
                c
                for c in ctx_objs
                if math.hypot(c["x"] - o["x"], c["y"] - o["y"]) <= 2.2
            ]
            if len(group) >= 3:
                mx = sum(c["x"] for c in group) / len(group)
                my = sum(c["y"] for c in group) / len(group)
                dist = math.hypot(mx - rx, my - ry)
                virtual_obj = {
                    "id": o["id"],
                    "label": f"{target_labels[0]}_cluster",
                    "x": round(mx, 2),
                    "y": round(my, 2),
                    "count": len(group),
                }
                scored.append(
                    (
                        1.0 + 1.5 * len(group) - 0.05 * dist,
                        len(group),
                        dist,
                        virtual_obj,
                    )
                )
                break

    scored.sort(key=lambda x: x[0], reverse=True)
    return scored
