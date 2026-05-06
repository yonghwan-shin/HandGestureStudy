import os
import glob
import json
import re
from collections import Counter
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# =============================================================================
# 0. CONFIGURATION
# =============================================================================
DATA_DIR = os.path.join(os.getcwd(), "DataSet", "Pilot")
OUT_DIR = os.path.join(os.getcwd(), "gesture_analysis_output")
os.makedirs(OUT_DIR, exist_ok=True)

HAND_SCHEMA = {
    "wrist": 0, "palm": 9,
    "thumb_tip": 5, "index_tip": 10, "middle_tip": 15, "ring_tip": 20, "pinky_tip": 25,
}


# =============================================================================
# 1. HELPERS & MATH
# =============================================================================
def get_joint_pos(joints, jid):
    for j in joints:
        if j["jointId"] == jid: return np.array([j["position"]["x"], j["position"]["y"], j["position"]["z"]],
                                                dtype=float)
    return np.array([np.nan, np.nan, np.nan], dtype=float)


def get_joint_rot(joints, jid):
    for j in joints:
        if j["jointId"] == jid and "rotation" in j:
            r = j["rotation"]
            return np.array([r["x"], r["y"], r["z"], r["w"]], dtype=float)
    return np.array([np.nan, np.nan, np.nan, np.nan], dtype=float)


def stack_joint(frames, key, jid, mode="pos"):
    return np.array([get_joint_pos(f[key], jid) if mode == "pos" else get_joint_rot(f[key], jid) if key in f else (
        [np.nan] * 3 if mode == "pos" else [np.nan] * 4) for f in frames], dtype=float)


def unity_to_plot_coords(arr_xyz):
    if len(arr_xyz.shape) == 1: return np.array([arr_xyz[0], arr_xyz[2], arr_xyz[1]])
    return np.column_stack([arr_xyz[:, 0], arr_xyz[:, 2], arr_xyz[:, 1]])


def quat_inv(q):
    return np.array([-q[0], -q[1], -q[2], q[3]])


def quat_mult(q1, q2):
    x1, y1, z1, w1 = q1[0], q1[1], q1[2], q1[3]
    x2, y2, z2, w2 = q2[0], q2[1], q2[2], q2[3]
    return np.array([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    ])


def quat_rotate(q, v):
    u, w = q[:3], q[3]
    return 2.0 * np.dot(u, v) * u + (w * w - np.dot(u, u)) * v + 2.0 * w * np.cross(u, v)


def extract_yaw_quat(q):
    forward = quat_rotate(q, np.array([0, 0, 1]))
    forward[1] = 0
    if np.linalg.norm(forward) < 1e-5: return np.array([0, 0, 0, 1])
    forward = forward / np.linalg.norm(forward)
    yaw_angle = np.arctan2(forward[0], forward[2])
    half_yaw = yaw_angle * 0.5
    return np.array([0, np.sin(half_yaw), 0, np.cos(half_yaw)])


# =============================================================================
# 2. 3D RENDERING
# =============================================================================
def set_axes_equal(ax, limits=None):
    ax.set_box_aspect([1, 1, 1])
    if limits is not None:
        ax.set_xlim3d(limits[0]);
        ax.set_ylim3d(limits[1]);
        ax.set_zlim3d(limits[2])
        return
    limits_arr = np.array([ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()])
    ranges, middles = np.abs(limits_arr[:, 1] - limits_arr[:, 0]), np.mean(limits_arr, axis=1)
    radius = 0.5 * np.max(ranges)
    ax.set_xlim3d([middles[0] - radius, middles[0] + radius]);
    ax.set_ylim3d([middles[1] - radius, middles[1] + radius]);
    ax.set_zlim3d([middles[2] - radius, middles[2] + radius])


def draw_realistic_hand(ax, j_dict, alpha=0.8, is_left=False):
    skintone, joint_color = ('#F1C27D', '#C08A4E') if not is_left else ('#E0AC69', '#C08A4E')
    palm_pts = [j_dict[pj] for pj in [0, 2, 6, 11, 16, 21] if pj in j_dict]
    if len(palm_pts) >= 3: ax.add_collection3d(
        Poly3DCollection([palm_pts], alpha=alpha, facecolors=skintone, edgecolors=joint_color, linewidths=1.0))
    fingers = [[(0, 2), (2, 3), (3, 4), (4, 5)], [(0, 6), (6, 7), (7, 8), (8, 9), (9, 10)],
               [(0, 11), (11, 12), (12, 13), (13, 14), (14, 15)], [(0, 16), (16, 17), (17, 18), (18, 19), (19, 20)],
               [(0, 21), (21, 22), (22, 23), (23, 24), (24, 25)]]
    for finger in fingers:
        for i, (j1, j2) in enumerate(finger):
            if j1 in j_dict and j2 in j_dict:
                p1, p2 = j_dict[j1], j_dict[j2]
                lw = max(4.0 - (i * 0.8), 1.5)
                ax.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], color=skintone, linewidth=lw, alpha=alpha,
                        solid_capstyle='round')
                ax.scatter(p1[0], p1[1], p1[2], color=joint_color, s=lw * 10, alpha=alpha)
                if i == len(finger) - 1: ax.scatter(p2[0], p2[1], p2[2], color=joint_color, s=lw * 8, alpha=alpha)


def draw_target_object(ax, obj_shape, pts):
    valid = ~np.isnan(pts).any(axis=1)
    pts = pts[valid]
    if len(pts) < 2: return
    min_p, max_p = np.min(pts, axis=0), np.max(pts, axis=0)
    c = (min_p + max_p) / 2.0
    dx, dy, dz = max_p - min_p
    rx, ry, rz = max(dx / 2 * 0.85, 0.05), max(dy / 2 * 0.85, 0.05), max(dz / 2 * 0.85, 0.05)
    c_str, a, lw = '#00CED1', 0.3, 1.5

    if obj_shape == "sphere":
        u, v = np.linspace(0, 2 * np.pi, 15), np.linspace(0, np.pi, 15)
        x = c[0] + rx * np.outer(np.cos(u), np.sin(v));
        y = c[1] + ry * np.outer(np.sin(u), np.sin(v));
        z = c[2] + rz * np.outer(np.ones(np.size(u)), np.cos(v))
        ax.plot_wireframe(x, y, z, color=c_str, alpha=a, linewidth=1)
    elif obj_shape == "cube":
        for d_x in [-1, 1]:
            for d_y in [-1, 1]:
                ax.plot([c[0] + d_x * rx, c[0] + d_x * rx], [c[1] + d_y * ry, c[1] + d_y * ry], [c[2] - rz, c[2] + rz],
                        color=c_str, alpha=a, linewidth=lw)
                ax.plot([c[0] + d_x * rx, c[0] + d_x * rx], [c[1] - ry, c[1] + ry], [c[2] + d_y * rz, c[2] + d_y * rz],
                        color=c_str, alpha=a, linewidth=lw)
                ax.plot([c[0] - rx, c[0] + rx], [c[1] + d_x * ry, c[1] + d_x * ry], [c[2] + d_y * rz, c[2] + d_y * rz],
                        color=c_str, alpha=a, linewidth=lw)


def draw_3d_segment(ax_seg, rw_plot, lw_plot, s, e, frames, json_data, color_val, phase, seg_idx, active_pts,
                    trial_limits):
    draw_target_object(ax_seg, json_data["target_object"], active_pts)
    handedness = json_data["segments"][seg_idx]["handedness"]

    # Solid line for Right Hand, Dashed line for Left Hand
    if handedness in ["right", "both"]:
        ax_seg.plot(rw_plot[s:e, 0], rw_plot[s:e, 1], rw_plot[s:e, 2], color=color_val, alpha=1.0, linewidth=3.5,
                    linestyle='solid')
        ax_seg.scatter(rw_plot[s, 0], rw_plot[s, 1], rw_plot[s, 2], color='lime', s=60, edgecolors='black', zorder=10)
        ax_seg.scatter(rw_plot[e, 0], rw_plot[e, 1], rw_plot[e, 2], color='red', s=60, edgecolors='black', zorder=10)
    if handedness in ["left", "both"]:
        ax_seg.plot(lw_plot[s:e, 0], lw_plot[s:e, 1], lw_plot[s:e, 2], color=color_val, alpha=0.7, linewidth=3.5,
                    linestyle='dashed')
        ax_seg.scatter(lw_plot[s, 0], lw_plot[s, 1], lw_plot[s, 2], color='lime', s=60, edgecolors='black', zorder=10)
        ax_seg.scatter(lw_plot[e, 0], lw_plot[e, 1], lw_plot[e, 2], color='red', s=60, edgecolors='black', zorder=10)

    z_floor = min(np.nanmin(rw_plot[s:e, 2]), np.nanmin(lw_plot[s:e, 2])) - 0.05
    if handedness in ["right", "both"]: ax_seg.plot(rw_plot[s:e, 0], rw_plot[s:e, 1], np.full(e - s, z_floor),
                                                    color='gray', alpha=0.15, linewidth=3.5)
    if handedness in ["left", "both"]: ax_seg.plot(lw_plot[s:e, 0], lw_plot[s:e, 1], np.full(e - s, z_floor),
                                                   color='gray', alpha=0.15, linewidth=3.5)

    mid_frame = frames[s + (e - s) // 2]
    hr = mid_frame.get("headRotation", {"x": 0, "y": 0, "z": 0, "w": 1})
    hq = np.array([hr["x"], hr["y"], hr["z"], hr["w"]])
    hy_inv = quat_inv(extract_yaw_quat(hq))

    j_dict_r, j_dict_l = {}, {}
    for j in mid_frame.get("rightHandJoints", []):
        j_dict_r[j["jointId"]] = unity_to_plot_coords(
            quat_rotate(hy_inv, np.array([j["position"]["x"], j["position"]["y"], j["position"]["z"]])))
    for j in mid_frame.get("leftHandJoints", []):
        j_dict_l[j["jointId"]] = unity_to_plot_coords(
            quat_rotate(hy_inv, np.array([j["position"]["x"], j["position"]["y"], j["position"]["z"]])))

    hand_alpha = 0.95 if phase == "static_hold" else 0.85

    if handedness in ["right", "both"]:
        draw_realistic_hand(ax_seg, j_dict_r, alpha=hand_alpha, is_left=False)
        if phase == "static_hold" and 9 in j_dict_r:
            ax_seg.scatter(j_dict_r[9][0], j_dict_r[9][1], j_dict_r[9][2], color=color_val, s=300, alpha=0.4)

    if handedness in ["left", "both"]:
        draw_realistic_hand(ax_seg, j_dict_l, alpha=hand_alpha, is_left=True)
        if phase == "static_hold" and 9 in j_dict_l:
            ax_seg.scatter(j_dict_l[9][0], j_dict_l[9][1], j_dict_l[9][2], color=color_val, s=300, alpha=0.4)

    plane = json_data["segments"][seg_idx].get("interaction_plane", "unknown")
    l_p = json_data['segments'][seg_idx]['left_hand_pose']
    r_p = json_data['segments'][seg_idx]['right_hand_pose']
    pose_str = l_p if handedness == "left" else (r_p if handedness == "right" else f"L:{l_p}|R:{r_p}")

    ax_seg.set_title(f"Seg {seg_idx + 1} [{phase}]\nPose: {pose_str} | Plane: {plane}", fontsize=10)

    if phase == "static_hold":
        anchor = j_dict_r.get(9, j_dict_l.get(9, np.array([0, 0, 0])))
        tight_limits = [[anchor[0] - 0.15, anchor[0] + 0.15], [anchor[1] - 0.15, anchor[1] + 0.15],
                        [anchor[2] - 0.15, anchor[2] + 0.15]]
        set_axes_equal(ax_seg, tight_limits)
    else:
        set_axes_equal(ax_seg, trial_limits)


# =============================================================================
# 3. REAL-TIME KINEMATIC STREAMER
# =============================================================================
class RealTimeKinematicSegmenter:
    def __init__(self):
        self.state = "IDLE"
        self.strokes, self.split_markers = [], []
        self.curr_start, self.stroke_max_v, self.last_split_time = 0, 0.0, -999.0

        self.prev_p_r, self.prev_p_l = None, None
        self.prev_q_dom = None

        self.ema_v_r, self.ema_v_l = np.zeros(3), np.zeros(3)
        self.ema_v_b, self.ema_a_b = np.zeros(3), np.zeros(3)
        self.ema_traj_w, self.ema_palm_w = 0.0, 0.0

        self.hist = {"v_mag": [], "a_mag": [], "body_v": [], "body_a": [], "local_v": [], "local_a": [], "traj_w": [],
                     "palm_w": []}

        self.alpha_v, self.alpha_a, self.alpha_w = 0.25, 0.25, 0.10
        self.IDLE_V_THRESH = 0.05
        self.MIN_STROKE_TIME = 0.40
        self.MIN_HOLD_TIME = 0.25

    def process(self, ts, lw_u, rw_u, l_rot_u, r_rot_u, head_rot_u):
        N = len(ts)
        lw_body, rw_body = np.zeros_like(lw_u), np.zeros_like(rw_u)
        vel_history = []

        for i in range(N):
            dt = ts[i] - ts[i - 1] if i > 0 else 0.011
            if dt <= 0: dt = 0.011

            head_yaw_q = extract_yaw_quat(head_rot_u[i])
            head_yaw_inv = quat_inv(head_yaw_q)

            if not np.isnan(lw_u[i]).all():
                lw_body[i] = quat_rotate(head_yaw_inv, lw_u[i])
                q_l_body = quat_mult(head_yaw_inv, l_rot_u[i])
            else:
                lw_body[i], q_l_body = lw_u[i], l_rot_u[i]

            if not np.isnan(rw_u[i]).all():
                rw_body[i] = quat_rotate(head_yaw_inv, rw_u[i])
                q_r_body = quat_mult(head_yaw_inv, r_rot_u[i])
            else:
                rw_body[i], q_r_body = rw_u[i], r_rot_u[i]

            if i == 0:
                self.prev_p_r = rw_body[i]
                self.prev_p_l = lw_body[i]
                self.prev_q_dom = q_r_body if not np.isnan(q_r_body).all() else q_l_body
                for k in self.hist: self.hist[k].append(0.0 if "mag" in k or "_w" in k else np.zeros(3))
                continue

            v_raw_r = (rw_body[i] - self.prev_p_r) / dt if not np.isnan(rw_body[i]).all() else np.zeros(3)
            v_raw_l = (lw_body[i] - self.prev_p_l) / dt if not np.isnan(lw_body[i]).all() else np.zeros(3)

            if np.linalg.norm(v_raw_r) > 3.0: v_raw_r = self.ema_v_r
            if np.linalg.norm(v_raw_l) > 3.0: v_raw_l = self.ema_v_l

            self.ema_v_r = self.alpha_v * v_raw_r + (1 - self.alpha_v) * self.ema_v_r
            self.ema_v_l = self.alpha_v * v_raw_l + (1 - self.alpha_v) * self.ema_v_l

            v_mag_r = np.linalg.norm(self.ema_v_r)
            v_mag_l = np.linalg.norm(self.ema_v_l)

            prev_ema_v_b = self.ema_v_b.copy()

            if v_mag_r > v_mag_l:
                self.ema_v_b = self.ema_v_r
                v_mag = v_mag_r
                q_dom = q_r_body
            else:
                self.ema_v_b = self.ema_v_l
                v_mag = v_mag_l
                q_dom = q_l_body

            a_raw_b = (self.ema_v_b - prev_ema_v_b) / dt
            self.ema_a_b = self.alpha_a * a_raw_b + (1 - self.alpha_a) * self.ema_a_b
            a_mag = np.linalg.norm(self.ema_a_b)

            vel_history.append(self.ema_v_b)
            if len(vel_history) > 10: vel_history.pop(0)

            q_inv = quat_inv(q_dom)
            local_v = quat_rotate(q_inv, self.ema_v_b)
            local_a = quat_rotate(q_inv, self.ema_a_b)

            inst_traj_w = 0.0
            prev_v_mag = np.linalg.norm(prev_ema_v_b)

            if v_mag > 0.02 and prev_v_mag > 0.02:
                cos_traj = np.clip(np.dot(self.ema_v_b, prev_ema_v_b) / (v_mag * prev_v_mag), -1.0, 1.0)
                raw_ang = np.degrees(np.arccos(cos_traj))
                if raw_ang > 90.0: raw_ang = 180.0 - raw_ang
                speed_confidence = np.clip((v_mag - 0.05) / 0.15, 0.0, 1.0)
                inst_traj_w = (raw_ang / dt) * speed_confidence

            q_dot = np.clip(np.abs(np.dot(q_dom, self.prev_q_dom)), 0.0, 1.0)
            inst_palm_w = np.degrees(2.0 * np.arccos(q_dot)) / dt

            self.ema_traj_w = self.alpha_w * inst_traj_w + (1 - self.alpha_w) * self.ema_traj_w
            self.ema_palm_w = self.alpha_w * inst_palm_w + (1 - self.alpha_w) * self.ema_palm_w

            self.hist["v_mag"].append(v_mag);
            self.hist["a_mag"].append(a_mag)
            self.hist["body_v"].append(np.array([self.ema_v_b[0], self.ema_v_b[2], self.ema_v_b[1]]))
            self.hist["body_a"].append(np.array([self.ema_a_b[0], self.ema_a_b[2], self.ema_a_b[1]]))
            self.hist["local_v"].append(local_v);
            self.hist["local_a"].append(local_a)
            self.hist["traj_w"].append(self.ema_traj_w);
            self.hist["palm_w"].append(self.ema_palm_w)

            if self.state == "IDLE":
                if v_mag > self.IDLE_V_THRESH or a_mag > 1.0:
                    self.state, self.curr_start, self.stroke_max_v, self.last_split_time = "MOVING", i, v_mag, ts[i]

            elif self.state == "MOVING":
                if v_mag > self.stroke_max_v: self.stroke_max_v = v_mag
                split_reason = None

                is_reversal = False
                if len(vel_history) == 10 and v_mag > 0.05:
                    old_v = vel_history[0]
                    old_v_mag = np.linalg.norm(old_v)
                    if old_v_mag > 0.05:
                        cos_sim = np.dot(self.ema_v_b, old_v) / (v_mag * old_v_mag)
                        if cos_sim < -0.7: is_reversal = True

                if v_mag < 0.03 and a_mag < 0.2:
                    if ts[i] - ts[self.curr_start] >= self.MIN_STROKE_TIME:
                        self.strokes.append((self.curr_start, i, "dynamic"))
                    self.state, self.curr_start, self.stroke_max_v, self.last_split_time = "HOLDING", i, v_mag, ts[i]

                elif (ts[i] - self.last_split_time) >= self.MIN_STROKE_TIME:
                    is_following_shape = self.ema_palm_w > 25.0
                    if self.ema_traj_w > 120.0 and not is_following_shape:
                        split_reason = "corner"
                    elif is_reversal:
                        split_reason = "linear_reversal"
                    elif v_mag < (self.stroke_max_v * 0.15) and a_mag > 1.0:
                        split_reason = "valley"

                if split_reason:
                    self.strokes.append((self.curr_start, i, "dynamic"))
                    self.split_markers.append((ts[i], v_mag, split_reason))
                    self.curr_start, self.stroke_max_v, self.last_split_time = i, v_mag, ts[i]
                    vel_history.clear()

            elif self.state == "HOLDING":
                if v_mag > self.IDLE_V_THRESH:
                    if ts[i] - ts[self.curr_start] >= self.MIN_HOLD_TIME:
                        self.strokes.append((self.curr_start, i, "static_hold"))
                    self.state, self.curr_start, self.stroke_max_v, self.last_split_time = "MOVING", i, v_mag, ts[i]
                    vel_history.clear()

            self.prev_p_r, self.prev_p_l, self.prev_q_dom = rw_body[i], lw_body[i], q_dom

        if self.state == "MOVING" and (ts[-1] - ts[self.curr_start]) >= self.MIN_STROKE_TIME:
            self.strokes.append((self.curr_start, N - 1, "dynamic"))
        elif self.state == "HOLDING" and (ts[-1] - ts[self.curr_start]) >= self.MIN_HOLD_TIME:
            self.strokes.append((self.curr_start, N - 1, "static_hold"))

        return self.strokes, self.hist, self.split_markers, lw_body, rw_body


# =============================================================================
# 4. CLASSIFICATIONS & RUNNER
# =============================================================================
def classify_interaction_plane(traj_plot):
    if len(traj_plot) < 5: return "point"
    variances = np.var(traj_plot, axis=0)
    total_var = np.sum(variances)
    if total_var < 1e-4: return "point"
    v_norm = variances / total_var
    weakest_axis_idx = np.argmin(v_norm)
    if v_norm[weakest_axis_idx] < 0.20:
        if weakest_axis_idx == 1:
            return "coronal_plane"
        elif weakest_axis_idx == 2:
            return "transverse_plane"
        elif weakest_axis_idx == 0:
            return "sagittal_plane"
    return "3d_volumetric"


def classify_handedness(l_traj, r_traj, l_pose, r_pose):
    l_valid, r_valid = l_traj[~np.isnan(l_traj).any(axis=1)], r_traj[~np.isnan(r_traj).any(axis=1)]
    l_path = float(np.sum(np.linalg.norm(np.diff(l_valid, axis=0), axis=1))) if len(l_valid) > 1 else 0.0
    r_path = float(np.sum(np.linalg.norm(np.diff(r_valid, axis=0), axis=1))) if len(r_valid) > 1 else 0.0

    l_active = (l_path > 0.05) or (l_pose not in ["resting", "neutral"])
    r_active = (r_path > 0.05) or (r_pose not in ["resting", "neutral"])

    if l_active and r_active:
        if l_path > (r_path * 4.0) and l_path > 0.05: return "left"
        if r_path > (l_path * 4.0) and r_path > 0.05: return "right"
        return "both"
    if l_active: return "left"
    if r_active: return "right"

    l_med = np.nanmedian(l_valid, axis=0) if len(l_valid) > 0 else np.array([0, 0, -99])
    r_med = np.nanmedian(r_valid, axis=0) if len(r_valid) > 0 else np.array([0, 0, -99])
    return "right" if r_med[2] > l_med[2] else "left"


def classify_hand_pose(hand_dict):
    to_cm = lambda x: float(np.nanmedian(np.linalg.norm(x, axis=1)) * 100.0)
    palm = hand_dict["palm"]

    d_index = to_cm(hand_dict["index_tip"] - palm)
    d_middle = to_cm(hand_dict["middle_tip"] - palm)
    d_ring = to_cm(hand_dict["ring_tip"] - palm)
    d_pinky = to_cm(hand_dict["pinky_tip"] - palm)

    if d_index > 7.0 and d_middle < 6.5 and d_ring < 6.5 and d_pinky < 6.5:
        return "pointing"

    pinch = to_cm(hand_dict["thumb_tip"] - hand_dict["index_tip"])
    ext = np.mean([d_index, d_middle, d_ring, d_pinky])
    spread = np.mean([
        to_cm(hand_dict["index_tip"] - hand_dict["middle_tip"]),
        to_cm(hand_dict["middle_tip"] - hand_dict["ring_tip"]),
        to_cm(hand_dict["ring_tip"] - hand_dict["pinky_tip"])
    ])

    if pinch <= 3.5 and ext >= 5.5: return "pinch/ok-sign"
    if ext >= 8.5 and spread >= 3.5: return "open_palm"
    if ext <= 8.0 and spread <= 3.2 and pinch > 3.0: return "c-shape/cup"
    if ext <= 8.5 and spread >= 3.2 and pinch > 4.0: return "claw"
    return "neutral"


def classify_trajectory(traj_plot):
    if len(traj_plot) < 8: return "point", "none", 0.0
    ranges = np.ptp(traj_plot, axis=0)
    dom_axis = ["horizontal", "depth", "vertical"][int(np.argmax(ranges))]
    total_path = float(np.sum(np.linalg.norm(np.diff(traj_plot, axis=0), axis=1)))
    linearity = float(np.linalg.norm(traj_plot[-1] - traj_plot[0])) / (total_path + 1e-9)
    return "complex", dom_axis, linearity


def classify_strategy(traj_plot, phase):
    if phase == "static_hold": return "static_posture"
    if phase in ["preparation_raise", "retraction_drop"]: return "N/A"
    total_path = float(np.sum(np.linalg.norm(np.diff(traj_plot, axis=0), axis=1)))
    linearity = float(np.linalg.norm(traj_plot[-1] - traj_plot[0])) / (total_path + 1e-9)
    return "contour_tracing" if linearity >= 0.5 else "surface_shaping"


def analyze_trial(file_path):
    with open(file_path, "r") as f:
        data = json.load(f)
    frames, ts = data["frames"], np.array([fr["timestamp"] for fr in data["frames"]])
    ts -= ts[0]

    lw_u = stack_joint(frames, "leftHandJoints", 0)
    rw_u = stack_joint(frames, "rightHandJoints", 0)
    l_rot_u = stack_joint(frames, "leftHandJoints", 0, mode="rot")
    r_rot_u = stack_joint(frames, "rightHandJoints", 0, mode="rot")
    head_rot_u = np.array(
        [[f.get("headRotation", {"x": 0, "y": 0, "z": 0, "w": 1})[k] for k in ["x", "y", "z", "w"]] for f in frames])

    rt_segmenter = RealTimeKinematicSegmenter()
    strokes, hist, markers, lw_body, rw_body = rt_segmenter.process(ts, lw_u, rw_u, l_rot_u, r_rot_u, head_rot_u)

    lw_plot, rw_plot = unity_to_plot_coords(lw_body), unity_to_plot_coords(rw_body)

    # Pass 1: Filter out tiny "dynamic" strokes (jitter) and convert to static_hold
    filtered_strokes = []
    for s, e, stype in strokes:
        if stype == "dynamic":
            l_path = np.sum(np.linalg.norm(np.diff(lw_plot[s:e + 1], axis=0), axis=1))
            r_path = np.sum(np.linalg.norm(np.diff(rw_plot[s:e + 1], axis=0), axis=1))
            if max(l_path, r_path) < 0.05:  # Less than 5cm traveled
                stype = "static_hold"
        filtered_strokes.append((s, e, stype))

    # Pass 2: Merge contiguous static holds
    merged_strokes = []
    for current_stroke in filtered_strokes:
        if not merged_strokes:
            merged_strokes.append(current_stroke)
            continue

        prev_s, prev_e, prev_type = merged_strokes[-1]
        curr_s, curr_e, curr_type = current_stroke

        # If both the previous and current strokes are static holds, merge them into one!
        if prev_type == "static_hold" and curr_type == "static_hold":
            merged_strokes[-1] = (prev_s, curr_e, "static_hold")
        else:
            merged_strokes.append(current_stroke)

    # Now continue with the rest of the logic using merged_strokes instead of filtered_strokes
    z_max_arr = np.nanmax([rw_plot[:, 2], lw_plot[:, 2]], axis=0)
    dyn_strokes = [i for i, x in enumerate(merged_strokes) if x[2] == "dynamic"]
    first_dyn = dyn_strokes[0] if dyn_strokes else -1
    last_dyn = dyn_strokes[-1] if dyn_strokes else -1

    final_strokes = []
    for i, (s, e, stype) in enumerate(merged_strokes):
        phase = stype
        if i == first_dyn and (z_max_arr[e] - z_max_arr[s]) > 0.15:
            phase = "preparation_raise"
        elif i == last_dyn and (z_max_arr[e] - z_max_arr[s]) < -0.15:
            phase = "retraction_drop"
        final_strokes.append((s, e, phase))

    obj_shape = re.search(r"Obj([a-zA-Z]+)(?:Parent)?_", os.path.basename(file_path)).group(1).lower()
    trial_json = {"file_name": os.path.basename(file_path), "target_object": obj_shape, "segments": []}

    for i, (s, e, phase) in enumerate(final_strokes):
        l_hand_dict = {k: stack_joint(frames, "leftHandJoints", v)[s:e + 1] for k, v in HAND_SCHEMA.items()}
        r_hand_dict = {k: stack_joint(frames, "rightHandJoints", v)[s:e + 1] for k, v in HAND_SCHEMA.items()}
        left_pose = classify_hand_pose(l_hand_dict)
        right_pose = classify_hand_pose(r_hand_dict)

        handedness = classify_handedness(lw_plot[s:e + 1], rw_plot[s:e + 1], left_pose, right_pose)

        if handedness == "left":
            rep_plot = lw_plot
        elif handedness == "right":
            rep_plot = rw_plot
        else:
            l_p = np.sum(np.linalg.norm(np.diff(lw_plot[s:e + 1], axis=0), axis=1))
            r_p = np.sum(np.linalg.norm(np.diff(rw_plot[s:e + 1], axis=0), axis=1))
            rep_plot = rw_plot if r_p > l_p else lw_plot

        traj_label, dom_axis, linearity = classify_trajectory(rep_plot[s:e + 1])
        plane = classify_interaction_plane(rep_plot[s:e + 1])

        trial_json["segments"].append({
            "segment_index": i + 1, "movement_phase": phase, "interaction_plane": plane,
            "strategy": classify_strategy(rep_plot[s:e + 1], phase),
            "duration_sec": round(float(ts[e] - ts[s]), 3), "handedness": handedness,
            "left_hand_pose": left_pose, "right_hand_pose": right_pose,
            "trajectory": traj_label, "dominant_axis": dom_axis, "linearity": round(float(linearity), 3)
        })

    return trial_json, ts, hist, final_strokes, rw_plot, lw_plot, frames, markers


def run_batch():
    for file_path in glob.glob(os.path.join(DATA_DIR, "Trial_Obj*.json")):
        base_name = os.path.splitext(os.path.basename(file_path))[0]
        trial_json, ts, hist, strokes, rw_plot, lw_plot, frames, markers = analyze_trial(file_path)

        viz_strokes = [(idx, s, e, ph) for idx, (s, e, ph) in enumerate(strokes) if
                       ph not in ["preparation_raise", "retraction_drop"]]

        # Reorganized 3x4 Layout matching the methodology
        fig = plt.figure(figsize=(24, 16))
        gs = gridspec.GridSpec(3, 4, figure=fig, height_ratios=[1, 1, 1.5], hspace=0.3)
        colors = ["#FF5733", "#33C1FF", "#7D33FF", "#FF33B8", "#33FF57", "#F0E68C", "#B333FF", "#33FFCC"]

        # ROW 1: Segmentation Context (Body-Aligned Macro Metrics) ====================
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.plot(ts, hist["v_mag"], color="black", label="Velocity (m/s)")
        ax1_twin = ax1.twinx()
        ax1_twin.plot(ts, hist["a_mag"], color="purple", alpha=0.5, label="Accel (m/s²)")
        for (m_ts, m_val, m_type) in markers: ax1.scatter(m_ts, m_val, color='red', marker='X', s=100, zorder=5)
        ax1.set_title("Magnitude Vel & Accel (Dominant Hand)");
        ax1.legend(loc='upper left');
        ax1_twin.legend(loc='upper right')

        ax2 = fig.add_subplot(gs[0, 1])
        body_v = np.array(hist["body_v"])
        ax2.plot(ts, body_v[:, 0], label="Lat (Right/Left)")
        ax2.plot(ts, body_v[:, 1], label="Depth (Away/Towards)")
        ax2.plot(ts, body_v[:, 2], label="Vert (Up/Down)")
        ax2.set_title("Body-Aligned Per-Axis Vel");
        ax2.legend(fontsize=8)

        ax3 = fig.add_subplot(gs[0, 2])
        body_a = np.array(hist["body_a"])
        ax3.plot(ts, body_a[:, 0], label="Lat Acc")
        ax3.plot(ts, body_a[:, 1], label="Depth Acc")
        ax3.plot(ts, body_a[:, 2], label="Vert Acc")
        ax3.set_title("Body-Aligned Per-Axis Accel");
        ax3.legend(fontsize=8)

        # ROW 2: Trajectory Characterization Context (Hand-Local Micro Metrics) ====================
        ax4 = fig.add_subplot(gs[1, 0])
        ax4.plot(ts, hist["traj_w"], color="darkorange", label="Traj AngVel (°/s) - Dampened")
        ax4.plot(ts, hist["palm_w"], color="darkcyan", linestyle="--", label="Palm AngVel (°/s)")
        ax4.set_title("Angular Velocity (Noise-Filtered)");
        ax4.legend(fontsize=8)

        ax5 = fig.add_subplot(gs[1, 1])
        local_v = np.array(hist["local_v"])
        ax5.plot(ts, local_v[:, 0], label="Local Right")
        ax5.plot(ts, local_v[:, 1], label="Local Up")
        ax5.plot(ts, local_v[:, 2], label="Local Forward")
        ax5.set_title("Hand-Coordinate Vel");
        ax5.legend(fontsize=8)

        ax6 = fig.add_subplot(gs[1, 2])
        local_a = np.array(hist["local_a"])
        ax6.plot(ts, local_a[:, 0], label="Local Right Acc")
        ax6.plot(ts, local_a[:, 1], label="Local Up Acc")
        ax6.plot(ts, local_a[:, 2], label="Local Forward Acc")
        ax6.set_title("Hand-Coordinate Accel");
        ax6.legend(fontsize=8)

        # COLUMN 4: Global 3D Space (Spanning Row 1 & 2) ====================
        ax7 = fig.add_subplot(gs[0:2, 3], projection="3d")
        act_pts = np.vstack([rw_plot[s:e] for _, s, e, _ in viz_strokes] + [lw_plot[s:e] for _, s, e, _ in
                                                                            viz_strokes]) if viz_strokes else lw_plot
        draw_target_object(ax7, trial_json["target_object"], act_pts)
        for i, (orig_idx, s, e, _) in enumerate(viz_strokes):
            # Solid line for Right hand, Dashed line for Left hand
            ax7.plot(rw_plot[s:e, 0], rw_plot[s:e, 1], rw_plot[s:e, 2], color=colors[orig_idx % len(colors)],
                     linewidth=2.5, linestyle='solid', label='Right Hand' if i == 0 else "")
            ax7.plot(lw_plot[s:e, 0], lw_plot[s:e, 1], lw_plot[s:e, 2], color=colors[orig_idx % len(colors)],
                     linewidth=2.5, linestyle='dashed', alpha=0.7, label='Left Hand' if i == 0 else "")
        ax7.set_title("Body-Aligned Trajectory (Filtered)");
        set_axes_equal(ax7)
        ax7.legend(loc='upper right', fontsize=8)

        # Apply Timeline Shading across Top 2 Rows
        for i, (s, e, phase) in enumerate(strokes):
            c_val = "gray" if phase in ["preparation_raise", "retraction_drop"] else colors[i % len(colors)]
            alpha_val = 0.1 if c_val == "gray" else 0.2
            for ax in [ax1, ax2, ax3, ax4, ax5, ax6]: ax.axvspan(ts[s], ts[e], color=c_val, alpha=alpha_val)

        # ROW 3: 3D Segments (Dynamic & Static Hold Segments Only) ====================
        gs_bot = gridspec.GridSpecFromSubplotSpec(1, max(1, len(viz_strokes)), subplot_spec=gs[2, :])
        for i, (orig_idx, s, e, phase) in enumerate(viz_strokes):
            ax_seg = fig.add_subplot(gs_bot[0, i], projection="3d")
            draw_3d_segment(ax_seg, rw_plot, lw_plot, s, e, frames, trial_json, colors[orig_idx % len(colors)], phase,
                            orig_idx, act_pts, None)

        plt.suptitle(f"Body-Aligned Multimodal Dashboard: {base_name}", fontsize=16)
        plt.savefig(os.path.join(OUT_DIR, f"{base_name}_viz.png"))
        plt.close()
        print(f"Processed {base_name}")


if __name__ == "__main__":
    run_batch()