import os
import glob
import json
import csv
import re
from collections import Counter
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.signal import find_peaks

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

BONE_LINKS = [
    (0, 2), (2, 3), (3, 4), (4, 5),  # Thumb
    (0, 6), (6, 7), (7, 8), (8, 9), (9, 10),  # Index
    (0, 11), (11, 12), (12, 13), (13, 14), (14, 15),  # Middle
    (0, 16), (16, 17), (17, 18), (18, 19), (19, 20),  # Ring
    (0, 21), (21, 22), (22, 23), (23, 24), (24, 25)  # Pinky
]

THRESH = {
    "speed_thresh": 0.05,
    "min_seg_dur": 0.50,
    "merge_gap_dur": 0.25,
    "peak_prom_frac": 0.25,
    "peak_prom_min": 0.01,
}

POSE_THRESH = {
    "ok_thumb_index_max": 3.0,
    "open_ext_mean_min": 8.5,
    "open_spread_min": 3.5,
    "handshake_ext_mean_min": 8.0,
    "handshake_spread_max": 3.0,
    "cshape_ext_mean_max": 8.0,
    "cshape_spread_max": 3.2,
    "claw_spread_min": 3.2,
}


# =============================================================================
# 1. HELPERS & MATH
# =============================================================================
def get_joint_pos(joints, jid):
    for j in joints:
        if j["jointId"] == jid:
            return np.array([j["position"]["x"], j["position"]["y"], j["position"]["z"]], dtype=float)
    return np.array([np.nan, np.nan, np.nan], dtype=float)


def get_joint_rot(joints, jid):
    for j in joints:
        if j["jointId"] == jid and "rotation" in j:
            r = j["rotation"]
            return np.array([r["x"], r["y"], r["z"], r["w"]], dtype=float)
    return np.array([np.nan, np.nan, np.nan, np.nan], dtype=float)


def stack_joint(frames, hand_key, jid, mode="pos"):
    vals = []
    for f in frames:
        if mode == "pos":
            vals.append(get_joint_pos(f[hand_key], jid))
        else:
            vals.append(get_joint_rot(f[hand_key], jid))
    return np.array(vals, dtype=float)


def unity_to_plot_coords(arr_xyz):
    if len(arr_xyz.shape) == 1: return np.array([arr_xyz[0], arr_xyz[2], arr_xyz[1]])
    return np.column_stack([arr_xyz[:, 0], arr_xyz[:, 2], arr_xyz[:, 1]])


def get_plane_normal(pts):
    valid = ~np.isnan(pts).any(axis=1)
    pts = pts[valid]
    if len(pts) < 10: return np.array([0, 0, 1])
    c = pts - np.mean(pts, axis=0)
    try:
        _, _, vh = np.linalg.svd(c, full_matrices=False)
        normal = vh[2]
        return normal if normal[2] >= 0 else -normal
    except:
        return np.array([0, 0, 1])


def set_axes_equal(ax):
    limits = np.array([ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()])
    ranges = np.abs(limits[:, 1] - limits[:, 0])
    middles = np.mean(limits, axis=1)
    radius = 0.5 * np.max(ranges)
    ax.set_xlim3d([middles[0] - radius, middles[0] + radius])
    ax.set_ylim3d([middles[1] - radius, middles[1] + radius])
    ax.set_zlim3d([middles[2] - radius, middles[2] + radius])


# =============================================================================
# 2. CLASSIFICATION & PHASE LOGIC
# =============================================================================
def classify_handedness(l_conf, r_conf, l_plot, r_plot, l_spd, r_spd, z_rest_threshold):
    l_active_conf = np.nanmean(l_conf) > 0.6
    r_active_conf = np.nanmean(r_conf) > 0.6
    l_active_mot = np.nanmax(l_spd) > THRESH["speed_thresh"] or np.nanmean(l_plot[:, 2]) > z_rest_threshold
    r_active_mot = np.nanmax(r_spd) > THRESH["speed_thresh"] or np.nanmean(r_plot[:, 2]) > z_rest_threshold

    l_active = l_active_conf and l_active_mot
    r_active = r_active_conf and r_active_mot

    if l_active and r_active: return "both"
    if l_active: return "left"
    if r_active: return "right"
    return "unknown"


def classify_symmetry(lw_seg, rw_seg):
    valid = ~np.isnan(lw_seg).any(axis=1) & ~np.isnan(rw_seg).any(axis=1)
    if valid.sum() < 10: return "N/A"
    l = lw_seg[valid] - np.nanmean(lw_seg[valid], axis=0)
    r = rw_seg[valid] - np.nanmean(rw_seg[valid], axis=0)
    r_mirror = r.copy();
    r_mirror[:, 0] *= -1.0
    corr = np.corrcoef(l.flatten(), r_mirror.flatten())[0, 1]
    if corr > 0.70: return "symmetric"
    if corr > 0.40: return "loosely-symmetric"
    return "asymmetric"


def classify_body_scale(two_hand_dist_cm, handedness):
    if handedness != "both" or np.isnan(two_hand_dist_cm):
        return {"label": "one-hand / N/A", "two_hand_distance_cm": None}
    if two_hand_dist_cm < 10:
        label = "very-tight"
    elif two_hand_dist_cm < 20:
        label = "hand-width"
    elif two_hand_dist_cm < 40:
        label = "medium-two-hand"
    elif two_hand_dist_cm < 60:
        label = "wide-two-hand"
    else:
        label = "very-wide-two-hand"
    return {"label": label, "two_hand_distance_cm": round(float(two_hand_dist_cm), 1)}


def classify_orientation_rich(rot_quats, hand_side):
    valid = ~np.isnan(rot_quats).any(axis=1)
    if valid.sum() == 0: return "unknown"

    def quat_to_forward(q):
        x, y, z, w = q
        return np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])

    vecs = np.array([quat_to_forward(q) for q in rot_quats[valid]])
    avg = np.nanmean(vecs, axis=0)
    if np.linalg.norm(avg) < 1e-9: return "unknown"
    avg = avg / np.linalg.norm(avg)
    v = np.array([avg[0], avg[2], avg[1]])

    labels = []
    if v[1] >= 0.35:
        labels.append("fwd")
    elif v[1] <= -0.35:
        labels.append("back")
    if v[2] >= 0.35:
        labels.append("up")
    elif v[2] <= -0.35:
        labels.append("down")
    if v[0] >= 0.35:
        labels.append("in" if hand_side == "left" else "out")
    elif v[0] <= -0.35:
        labels.append("out" if hand_side == "left" else "in")

    if not labels:
        ax = int(np.argmax(np.abs(v)))
        sign = np.sign(v[ax])
        if ax == 0: return "in" if (sign > 0 and hand_side == "left") or (sign < 0 and hand_side == "right") else "out"
        if ax == 1: return "fwd" if sign > 0 else "back"
        return "up" if sign > 0 else "down"
    return "-".join(labels)


def classify_strategy(traj_plot, phase):
    if "hold" in phase: return "boundary_framing"
    if "prep" in phase or "retract" in phase: return "N/A"

    total_path = float(np.sum(np.linalg.norm(np.diff(traj_plot, axis=0), axis=1)))
    end2end = float(np.linalg.norm(traj_plot[-1] - traj_plot[0]))
    linearity = end2end / (total_path + 1e-9)

    centered = traj_plot - np.nanmean(traj_plot, axis=0)
    try:
        _, s, _ = np.linalg.svd(centered, full_matrices=False)
        planarity = float(s[1] / (s[0] + 1e-9)) if len(s) > 1 else 0.0
    except:
        planarity = 0.0

    if total_path < 0.12 or (total_path < 0.25 and linearity < 0.30): return "boundary_framing"
    if linearity >= 0.70 and total_path >= 0.15: return "contour_tracing"
    if planarity > 0.25 and total_path >= 0.25: return "surface_shaping"

    if linearity >= 0.5: return "contour_tracing"
    return "surface_shaping"


def segment_by_phases(ts, spd_smooth, rw_plot, lw_plot):
    active = spd_smooth > THRESH["speed_thresh"]
    runs, in_run, start = [], False, 0
    for i, flag in enumerate(active):
        if flag and not in_run:
            start, in_run = i, True
        elif not flag and in_run:
            runs.append((start, i - 1)); in_run = False
    if in_run: runs.append((start, len(active) - 1))

    if runs:
        merged_active = [runs[0]]
        for nxt in runs[1:]:
            if (ts[nxt[0]] - ts[merged_active[-1][1]]) <= THRESH["merge_gap_dur"]:
                merged_active[-1] = (merged_active[-1][0], nxt[1])
            else:
                merged_active.append(nxt)
        merged_active = [r for r in merged_active if ts[r[1]] - ts[r[0]] >= THRESH["min_seg_dur"]]
    else:
        merged_active = []

    z_max_arr = np.nanmax([rw_plot[:, 2], lw_plot[:, 2]], axis=0)
    z_min = np.nanmin(z_max_arr)
    all_segments = []
    last_e = 0

    for (s, e) in merged_active:
        if s > last_e and (ts[s] - ts[last_e]) >= THRESH["min_seg_dur"]:
            z_avg = np.nanmean(z_max_arr[last_e:s])
            if z_avg > z_min + 0.15:
                all_segments.append((last_e, s, "static_hold"))
        all_segments.append((s, e, "dynamic"))
        last_e = e

    if len(ts) - 1 > last_e and (ts[-1] - ts[last_e]) >= THRESH["min_seg_dur"]:
        z_avg = np.nanmean(z_max_arr[last_e:])
        if z_avg > z_min + 0.15:
            all_segments.append((last_e, len(ts) - 1, "static_hold"))

    if not all_segments: return [(0, len(ts) - 1, "static_hold")]

    final_segments = []
    win, step = 30, 20
    for (s, e, seg_type) in all_segments:
        if seg_type == "static_hold" or ts[e] - ts[s] < 1.0:
            final_segments.append((s, e, seg_type))
            continue

        splits, last_split_time = [s], ts[s]
        normals = [get_plane_normal(rw_plot[max(s, i - win // 2):min(e, i + win // 2)]) for i in range(s, e + 1)]
        i = 0
        while i < len(normals) - step:
            dot = np.clip(np.dot(normals[i], normals[i + step]), -1.0, 1.0)
            if np.degrees(np.arccos(dot)) > 45:
                split_idx = s + i + step // 2
                if ts[split_idx] - last_split_time > 0.8 and ts[e] - ts[split_idx] > 0.8:
                    splits.append(split_idx)
                    last_split_time = ts[split_idx]
                    i += step * 2
            i += 1
        splits.append(e)
        for j in range(len(splits) - 1):
            final_segments.append((splits[j], splits[j + 1], "dynamic"))

    final_segments.sort(key=lambda x: x[0])

    strokes = []
    for i, (s, e, seg_type) in enumerate(final_segments):
        z_diff = z_max_arr[e] - z_max_arr[s]
        phase = seg_type
        if i == 0 and seg_type == "dynamic" and z_diff > 0.15:
            phase = "preparation_raise"
        elif i == len(final_segments) - 1 and seg_type == "dynamic" and z_diff < -0.15:
            phase = "retraction_drop"
        strokes.append((s, e, phase))

    return strokes


def classify_hand_pose(hand_dict):
    to_cm = lambda x: float(np.nanmedian(np.linalg.norm(x, axis=1)) * 100.0)
    palm = hand_dict["palm"]

    pinch = to_cm(hand_dict["thumb_tip"] - hand_dict["index_tip"])
    ext = np.mean([to_cm(hand_dict[f"{f}_tip"] - palm) for f in ["index", "middle", "ring", "pinky"]])
    spread = np.mean([to_cm(hand_dict["index_tip"] - hand_dict["middle_tip"]),
                      to_cm(hand_dict["middle_tip"] - hand_dict["ring_tip"]),
                      to_cm(hand_dict["ring_tip"] - hand_dict["pinky_tip"])])

    if pinch <= POSE_THRESH["ok_thumb_index_max"] and ext >= 5.5: return "ok-sign"
    if ext >= POSE_THRESH["open_ext_mean_min"] and spread >= POSE_THRESH["open_spread_min"]: return "open"
    if ext <= POSE_THRESH["cshape_ext_mean_max"] and spread <= POSE_THRESH["cshape_spread_max"] and pinch > POSE_THRESH[
        "ok_thumb_index_max"]: return "c-shape"
    if ext <= 8.5 and spread >= POSE_THRESH["claw_spread_min"] and pinch > 4.0: return "claw"
    return "neutral"


def classify_trajectory(traj_plot):
    if len(traj_plot) < 8: return "point/hold", "none", 0.0
    ranges = np.ptp(traj_plot, axis=0)
    dom_axis = ["horizontal", "depth", "vertical"][int(np.argmax(ranges))]
    total_path = float(np.sum(np.linalg.norm(np.diff(traj_plot, axis=0), axis=1)))
    linearity = float(np.linalg.norm(traj_plot[-1] - traj_plot[0])) / (total_path + 1e-9)

    c = traj_plot - np.nanmean(traj_plot, axis=0)
    _, s, _ = np.linalg.svd(c, full_matrices=False)
    planarity = float(s[1] / (s[0] + 1e-9)) if len(s) > 1 else 0.0
    closure = float(np.linalg.norm(traj_plot[-1] - traj_plot[0]) / (total_path + 1e-9))

    if total_path < 0.03: return "point/hold", dom_axis, linearity
    if linearity > 0.72: return f"linear-{dom_axis}", dom_axis, linearity
    if planarity > 0.30 and closure < 0.25: return f"circular-{dom_axis}-plane", dom_axis, linearity
    if planarity > 0.22: return f"arc/planar-{dom_axis}", dom_axis, linearity
    return "complex", dom_axis, linearity


def generate_nl_summary(trial_data):
    target = trial_data.get("target_object", "an unknown object")
    desc = [f"Trial Summary: The user described a {target}."]
    desc.append("\nSegment breakdown:")

    hands_used = []
    strats = []

    for seg in trial_data["segments"]:
        idx = seg["segment_index"]
        phase = seg["movement_phase"].replace("_", " ")
        strat = seg["strategy"].replace("_", " ")
        hand = seg["handedness"]
        pose = seg["segment_pose"]
        orient = seg["palm_orientation"]
        strats.append(strat)

        if hand != "unknown" and hand != "N/A":
            hands_used.append(hand)

        if hand == "both":
            scale = seg["body_scale_label"].replace("-", " ")
            line = f" - Segment {idx}: A {phase} bimanual gesture ({strat}) using a '{pose}' pose, palms facing [{orient}], with hands held at {scale} distance."
        elif hand in ["left", "right"]:
            line = f" - Segment {idx}: A {phase} one-handed ({hand}) gesture ({strat}) using a '{pose}' pose, palm facing [{orient}]."
        else:
            line = f" - Segment {idx}: A {phase} movement ({strat})."

        desc.append(line)

    hands_summary = "both hands" if "both" in hands_used else (hands_used[0] + " hand" if hands_used else "their hands")
    clean_strats = [s for s in set(strats) if s != "N/A"]
    strat_text = f", employing strategies like {', '.join(clean_strats)}" if clean_strats else ""

    desc.append(f"\nOverall Summary: The user described the {target} using {hands_summary}{strat_text}.")
    return "\n".join(desc)


# =============================================================================
# 3. MAIN ANALYSIS LOOP
# =============================================================================
def analyze_trial(file_path):
    with open(file_path, "r") as f:
        data = json.load(f)
    frames = data["frames"]
    ts = np.array([fr["timestamp"] for fr in frames]);
    ts -= ts[0]

    lw = stack_joint(frames, "leftHandJoints", HAND_SCHEMA["wrist"])
    rw = stack_joint(frames, "rightHandJoints", HAND_SCHEMA["wrist"])
    rw_plot = unity_to_plot_coords(rw)
    lw_plot = unity_to_plot_coords(lw)

    l_conf = np.array([fr.get("leftHandConfidence", np.nan) for fr in frames], dtype=float)
    r_conf = np.array([fr.get("rightHandConfidence", np.nan) for fr in frames], dtype=float)

    l_rot = stack_joint(frames, "leftHandJoints", HAND_SCHEMA["wrist"], mode="rot")
    r_rot = stack_joint(frames, "rightHandJoints", HAND_SCHEMA["wrist"], mode="rot")

    dt = np.diff(ts);
    dt = np.where(dt == 0, 1e-6, dt)
    dp_l = np.linalg.norm(np.diff(lw, axis=0), axis=1) / dt
    dp_r = np.linalg.norm(np.diff(rw, axis=0), axis=1) / dt
    spd_l = np.concatenate([[0], dp_l])
    spd_r = np.concatenate([[0], dp_r])

    # Calculate Rest Threshold to ignore tracking jitter
    z_rest_threshold = np.nanmin(np.nanmax([rw_plot[:, 2], lw_plot[:, 2]], axis=0)) + 0.15

    # Zero out speed if hand is resting to prevent jitter spikes from triggering false segments
    l_active_z = lw_plot[:, 2] > z_rest_threshold
    r_active_z = rw_plot[:, 2] > z_rest_threshold
    spd_l_clean = np.where(l_active_z, spd_l, 0.0)
    spd_r_clean = np.where(r_active_z, spd_r, 0.0)

    spd_comb = np.nanmax([spd_l_clean, spd_r_clean], axis=0)
    spd_smooth = np.convolve(spd_comb, np.ones(5) / 5, mode='same')

    strokes = segment_by_phases(ts, spd_smooth, rw_plot, lw_plot)

    obj_shape = "unknown"
    match = re.search(r"Obj([a-zA-Z]+)(?:Parent)?_", os.path.basename(file_path))
    if match: obj_shape = match.group(1).lower()

    trial_json = {"file_name": os.path.basename(file_path), "target_object": obj_shape, "segments": []}
    csv_rows = []

    for i, (s, e, phase) in enumerate(strokes):
        l_hand_dict = {k: stack_joint(frames, "leftHandJoints", v)[s:e + 1] for k, v in HAND_SCHEMA.items() if
                       "rot" not in k}
        r_hand_dict = {k: stack_joint(frames, "rightHandJoints", v)[s:e + 1] for k, v in HAND_SCHEMA.items() if
                       "rot" not in k}

        handedness = classify_handedness(l_conf[s:e + 1], r_conf[s:e + 1], lw_plot[s:e + 1], rw_plot[s:e + 1],
                                         spd_l_clean[s:e + 1], spd_r_clean[s:e + 1], z_rest_threshold)

        left_pose = classify_hand_pose(l_hand_dict) if handedness in ["left", "both"] else "resting"
        right_pose = classify_hand_pose(r_hand_dict) if handedness in ["right", "both"] else "resting"

        if handedness == "both":
            segment_pose = Counter([left_pose, right_pose]).most_common(1)[0][0]
        elif handedness == "left":
            segment_pose = left_pose
        elif handedness == "right":
            segment_pose = right_pose
        else:
            segment_pose = "unknown"

        symmetry = classify_symmetry(lw[s:e + 1], rw[s:e + 1]) if handedness == "both" else "N/A"

        left_orient = classify_orientation_rich(l_rot[s:e + 1], "left") if handedness in ["left", "both"] else "N/A"
        right_orient = classify_orientation_rich(r_rot[s:e + 1], "right") if handedness in ["right", "both"] else "N/A"
        if handedness == "both":
            palm_orientation = f"L:{left_orient} / R:{right_orient}"
        elif handedness == "left":
            palm_orientation = left_orient
        elif handedness == "right":
            palm_orientation = right_orient
        else:
            palm_orientation = "unknown"

        two_hand_dist_cm = float(
            np.nanmedian(np.linalg.norm(lw[s:e + 1] - rw[s:e + 1], axis=1) * 100.0)) if handedness == "both" else np.nan
        body_scale = classify_body_scale(two_hand_dist_cm, handedness)

        rep_plot = lw_plot if handedness == "left" else rw_plot
        if handedness == "both": rep_plot = (lw_plot + rw_plot) / 2

        traj_label, dom_axis, linearity = classify_trajectory(rep_plot[s:e + 1])
        strategy = classify_strategy(rep_plot[s:e + 1], phase)

        axis_idx = ["horizontal", "depth", "vertical"].index(dom_axis)
        sig = np.convolve(rep_plot[s:e + 1, axis_idx], np.ones(5) / 5, mode='same')
        prom = max(THRESH["peak_prom_min"], THRESH["peak_prom_frac"] * float(np.nanstd(sig)))
        pks, _ = find_peaks(sig, distance=10, prominence=prom)
        trs, _ = find_peaks(-sig, distance=10, prominence=prom)
        cycles = int(min(len(pks), len(trs)))
        pattern = f"cyclic ({cycles} cycles)" if cycles >= 2 else "directional"

        seg_data = {
            "file_name": os.path.basename(file_path),
            "target_object": obj_shape,
            "segment_index": i + 1,
            "movement_phase": phase,
            "strategy": strategy,
            "time_start_sec": round(float(ts[s]), 3),
            "time_end_sec": round(float(ts[e]), 3),
            "duration_sec": round(float(ts[e] - ts[s]), 3),
            "handedness": handedness,
            "symmetry": symmetry,
            "segment_pose": segment_pose,
            "left_pose": left_pose,
            "right_pose": right_pose,
            "palm_orientation": palm_orientation,
            "body_scale_label": body_scale["label"],
            "two_hand_distance_cm": body_scale["two_hand_distance_cm"],
            "trajectory": traj_label,
            "dominant_axis": dom_axis,
            "pattern": pattern,
            "linearity": round(float(linearity), 3)
        }
        trial_json["segments"].append(seg_data)
        csv_rows.append(seg_data)

    return trial_json, csv_rows, ts, spd_smooth, strokes, rw_plot, lw_plot, frames


def run_batch():
    all_csv_rows = []
    json_files = glob.glob(os.path.join(DATA_DIR, "*.json"))

    for file_path in json_files:
        if not os.path.isfile(file_path): continue

        base_name = os.path.splitext(os.path.basename(file_path))[0]
        trial_json, csv_rows, ts, spd_smooth, strokes, rw_plot, lw_plot, frames = analyze_trial(file_path)
        all_csv_rows.extend(csv_rows)

        # 1. Output JSON
        with open(os.path.join(OUT_DIR, f"{base_name}_analysis.json"), "w") as f:
            json.dump(trial_json, f, indent=4)

        # 2. Output Natural Language Summary
        nl_text = generate_nl_summary(trial_json)
        with open(os.path.join(OUT_DIR, f"{base_name}_summary.txt"), "w") as f:
            f.write(nl_text)

        # 3. Output Visualization Dashboard
        num_seg = len(strokes)
        plot_cols = max(1, num_seg)
        fig = plt.figure(figsize=(max(18, 5 * plot_cols), 12))

        gs_top = gridspec.GridSpec(2, 3, figure=fig)
        gs_bot = gridspec.GridSpec(2, plot_cols, figure=fig)
        colors = ["#FF5733", "#33C1FF", "#7D33FF", "#FF33B8", "#33FF57", "#F0E68C", "#B333FF", "#33FFCC"]

        ax1 = fig.add_subplot(gs_top[0, 0])
        ax1.plot(ts, spd_smooth, color="gray")
        for i, (s, e, phase) in enumerate(strokes):
            ls = "--" if "hold" in phase else "-"
            ax1.axvspan(ts[s], ts[e], color=colors[i % len(colors)], alpha=0.2,
                        label=f"S{i + 1} ({phase.split('_')[0]})")
        ax1.set_title("Temporal Segmentation (Cleaned)");
        ax1.legend(loc='upper right', fontsize=8)

        ax2 = fig.add_subplot(gs_top[0, 1])
        r_thumb = stack_joint(frames, "rightHandJoints", HAND_SCHEMA["thumb_tip"])
        r_index = stack_joint(frames, "rightHandJoints", HAND_SCHEMA["index_tip"])
        l_thumb = stack_joint(frames, "leftHandJoints", HAND_SCHEMA["thumb_tip"])
        l_index = stack_joint(frames, "leftHandJoints", HAND_SCHEMA["index_tip"])

        ax2.plot(ts, np.linalg.norm(r_thumb - r_index, axis=1) * 100, color="orange", label="R Thumb-Index (cm)")
        ax2.plot(ts, np.linalg.norm(l_thumb - l_index, axis=1) * 100, color="royalblue", label="L Thumb-Index (cm)")
        for i, (s, e, _) in enumerate(strokes): ax2.axvspan(ts[s], ts[e], color=colors[i % len(colors)], alpha=0.2)
        ax2.set_title("Pose Distance");
        ax2.legend(loc='upper right', fontsize=8)

        ax3 = fig.add_subplot(gs_top[0, 2], projection="3d")
        ax3.plot(rw_plot[:, 0], rw_plot[:, 1], rw_plot[:, 2], color="lightgray", alpha=0.3, label="Right (All)")
        ax3.plot(lw_plot[:, 0], lw_plot[:, 1], lw_plot[:, 2], color="darkgray", alpha=0.3, linestyle="--",
                 label="Left (All)")
        for i, (s, e, _) in enumerate(strokes):
            c = colors[i % len(colors)]
            ax3.plot(rw_plot[s:e, 0], rw_plot[s:e, 1], rw_plot[s:e, 2], color=c, linewidth=2.5)
            ax3.plot(lw_plot[s:e, 0], lw_plot[s:e, 1], lw_plot[s:e, 2], color=c, linewidth=2.5, linestyle="--")
        ax3.set_title(f"Global 3D Trajectory [Target: {trial_json['target_object']}]")
        ax3.legend(loc='upper right', fontsize=8);
        set_axes_equal(ax3)

        for i, (s, e, phase) in enumerate(strokes):
            ax_seg = fig.add_subplot(gs_bot[1, i], projection="3d")
            c = colors[i % len(colors)]

            ax_seg.plot(rw_plot[s:e, 0], rw_plot[s:e, 1], rw_plot[s:e, 2], color=c, alpha=0.4, linewidth=4)
            ax_seg.plot(lw_plot[s:e, 0], lw_plot[s:e, 1], lw_plot[s:e, 2], color=c, alpha=0.4, linewidth=2,
                        linestyle="--")

            mid_frame = frames[s + (e - s) // 2]
            j_dict_r = {j["jointId"]: unity_to_plot_coords(
                np.array([j["position"]["x"], j["position"]["y"], j["position"]["z"]]))
                        for j in mid_frame["rightHandJoints"]}
            j_dict_l = {j["jointId"]: unity_to_plot_coords(
                np.array([j["position"]["x"], j["position"]["y"], j["position"]["z"]]))
                        for j in mid_frame["leftHandJoints"]}

            handedness = trial_json["segments"][i]["handedness"]
            if handedness in ["right", "both"]:
                for j1, j2 in BONE_LINKS:
                    if j1 in j_dict_r and j2 in j_dict_r:
                        p1, p2 = j_dict_r[j1], j_dict_r[j2]
                        ax_seg.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], color="black", linewidth=2.5,
                                    marker='o', markersize=3)

            if handedness in ["left", "both"]:
                for j1, j2 in BONE_LINKS:
                    if j1 in j_dict_l and j2 in j_dict_l:
                        p1, p2 = j_dict_l[j1], j_dict_l[j2]
                        ax_seg.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], color="dimgray", linewidth=2.0,
                                    linestyle=":", marker='o', markersize=2)

            strat = trial_json["segments"][i]["strategy"]
            pose = trial_json["segments"][i]["segment_pose"]
            ax_seg.set_title(f"Seg {i + 1} [{phase}]\nStrat: {strat}\nPose: {pose}", fontsize=10)
            set_axes_equal(ax_seg)

        plt.suptitle(f"Dashboard: {base_name}", fontsize=16)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f"{base_name}_viz.png"))
        plt.close()
        print(f"Processed {base_name}")

    if all_csv_rows:
        csv_path = os.path.join(OUT_DIR, "segment_summary.csv")
        try:
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=all_csv_rows[0].keys())
                writer.writeheader()
                writer.writerows(all_csv_rows)
            print(f"\nBatch processing complete. Outputs saved to: {OUT_DIR}")
        except PermissionError:
            import time
            fallback_name = f"segment_summary_alt_{int(time.time())}.csv"
            fallback_path = os.path.join(OUT_DIR, fallback_name)
            with open(fallback_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=all_csv_rows[0].keys())
                writer.writeheader()
                writer.writerows(all_csv_rows)
            print(
                f"\n[WARNING] 'segment_summary.csv' is open in another program (like Excel). Saved summary as '{fallback_name}' instead.")


if __name__ == "__main__":
    run_batch()