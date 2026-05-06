import json
import os
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ══════════════════════════════════════════════════════════════════════════════
# CONSTANTS
# ══════════════════════════════════════════════════════════════════════════════
FINGERS  = ['Thumb', 'Index', 'Middle', 'Ring', 'Pinky']
FEATURES = ['Curl', 'Flexion', 'Abduction', 'Opposition']

FEATURE_RANGES = {
    'Curl':       (180, 270),
    'Flexion':    (140, 270),
    'Abduction':  (0,   35),
    'Opposition': (0,   0.25),
}

HAND_BONES = [
    (0, 2),  (2, 3),  (3, 4),  (4, 5),
    (0, 6),  (6, 7),  (7, 8),  (8, 9),
    (0, 10), (10, 11), (11, 12), (12, 13),
    (0, 14), (14, 15), (15, 16), (16, 17),
    (0, 18), (18, 19), (19, 20), (20, 21),
]

BODY_BONES = [
    (0, 1), (1, 2), (2, 3), (3, 4), (4, 5),
    (5, 6), (6, 7),
    (5, 8),  (8, 10), (10, 11),
    (5, 13), (13, 15), (15, 16),
]

# OVRBody hand bone definitions (body joint ID space)
BODY_LEFT_HAND_BONES = [
    (19, 18),
    (19, 20), (20, 21), (21, 22), (22, 23),
    (19, 24), (24, 25), (25, 26), (26, 27), (27, 28),
    (19, 29), (29, 30), (30, 31), (31, 32), (32, 33),
    (19, 34), (34, 35), (35, 36), (36, 37), (37, 38),
    (19, 39), (39, 40), (40, 41), (41, 42), (42, 43),
    (24, 29), (29, 34), (34, 39),
]
BODY_RIGHT_HAND_BONES = [
    (45, 44),
    (45, 46), (46, 47), (47, 48), (48, 49),
    (45, 50), (50, 51), (51, 52), (52, 53), (53, 54),
    (45, 55), (55, 56), (56, 57), (57, 58), (58, 59),
    (45, 60), (60, 61), (61, 62), (62, 63), (63, 64),
    (45, 65), (65, 66), (66, 67), (67, 68), (68, 69),
    (50, 55), (55, 60), (60, 65),
]

BODY_CORE_IDS       = set(range(18))
BODY_LEFT_HAND_IDS  = set(range(18, 44))
BODY_RIGHT_HAND_IDS = set(range(44, 70))

HEAD_ARROW_LEN = 0.18   # meters — length of gaze direction arrow

# ══════════════════════════════════════════════════════════════════════════════
# DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════

def plotly_draw(file_path,filename):
    with open(file_path, 'r') as f:
        data = json.load(f)
    frames_data = data['frames']

    # ══════════════════════════════════════════════════════════════════════════════
    # HELPERS
    # ══════════════════════════════════════════════════════════════════════════════
    def u2p(x, y, z):
        """Unity world (X,Y,Z) → Plotly axes (X=X, Y=Z_depth, Z=Y_up)."""
        return x, z, y


    def get_trace_data(joints_list, bones_def, joint_ids=None):
        """
        Extract 3D markers and bone line segments from a joint list.
        joint_ids: restrict MARKERS to this set of jointIds (lines use all).
        """
        joint_dict = {j['jointId']: u2p(j['position']['x'],
                                         j['position']['y'],
                                         j['position']['z'])
                      for j in joints_list}

        source = joints_list if joint_ids is None \
                 else [j for j in joints_list if j['jointId'] in joint_ids]
        mx, my, mz = [], [], []
        for j in source:
            p = j['position']
            px, py, pz = u2p(p['x'], p['y'], p['z'])
            mx.append(px); my.append(py); mz.append(pz)

        lx, ly, lz = [], [], []
        for parent, child in bones_def:
            if parent in joint_dict and child in joint_dict:
                p1, p2 = joint_dict[parent], joint_dict[child]
                lx.extend([p1[0], p2[0], None])
                ly.extend([p1[1], p2[1], None])
                lz.extend([p1[2], p2[2], None])
        return mx, my, mz, lx, ly, lz

    def get_head_trace_data(frame,
                            arrow_len=HEAD_ARROW_LEN,
                            use_relative=True):
        """
        Build head marker and gaze arrow from either relative or absolute head pose.

        If use_relative=True:
          - use 'RelativeHeadPosition' and 'RelativeHeadRotation'
        Else:
          - fall back to 'headPosition' and 'headRotation'
        """
        pos_key = 'RelativeHeadPosition' if use_relative else 'headPosition'
        rot_key = 'RelativeHeadRotation' if use_relative else 'headRotation'

        hp = frame.get(pos_key) or frame.get('headPosition', {})
        hr = frame.get(rot_key) or frame.get('headRotation', {})
        if not hp or not hr:
            return [], [], [], [], [], []

        # position in tracking space → Plotly
        hx, hy, hz = u2p(hp['x'], hp['y'], hp['z'])

        # quaternion
        qx = hr.get('x', 0.0)
        qy = hr.get('y', 0.0)
        qz = hr.get('z', 0.0)
        qw = hr.get('w', 1.0)

        # rotate Unity forward (0,0,1) by q
        fx_u = 2*(qx*qz + qy*qw)
        fy_u = 2*(qy*qz - qx*qw)
        fz_u = 1.0 - 2*(qx*qx + qy*qy)

        dfx, dfy, dfz = u2p(fx_u, fy_u, fz_u)

        ex = hx + dfx * arrow_len
        ey = hy + dfy * arrow_len
        ez = hz + dfz * arrow_len

        return [hx], [hy], [hz], [hx, ex, None], [hy, ey, None], [hz, ez, None]
    def get_finger_feature_matrix(finger_features):
        """
        Returns:
          z      – (features × fingers) normalized floats [0,1]
          text   – same shape, raw value labels (e.g., '198.5°')
          state  – same shape, state strings (e.g., '4' or 'Flexion:Closed')
        """
        z      = np.full((len(FEATURES), len(FINGERS)), np.nan)
        text   = np.full((len(FEATURES), len(FINGERS)), '',  dtype=object)
        state  = np.full((len(FEATURES), len(FINGERS)), '',  dtype=object)

        for entry in finger_features:
            finger  = entry['finger']
            feature = entry['feature']
            if finger not in FINGERS or feature not in FEATURES:
                continue

            fi  = FINGERS.index(finger)
            fe  = FEATURES.index(feature)
            val = entry['value']
            lo, hi = FEATURE_RANGES[feature]

            # normalized value for color
            z[fe, fi] = np.clip((val - lo) / (hi - lo), 0.0, 1.0)

            # raw value label
            unit = 'm' if feature == 'Opposition' else '°'
            text[fe, fi] = f"{val:.3f}{unit}"

            # discrete state (can be '', numeric ID, or label)
            s = entry.get('state')
            state[fe, fi] = '' if s is None else str(s)

        return z.tolist(), text.tolist(), state.tolist()
    def classify_hand_pose(finger_features):
        vals = {}
        for entry in finger_features:
            f, feat, val = entry['finger'], entry['feature'], entry['value']
            if f not in vals: vals[f] = {}
            vals[f][feat] = val
        if not vals:
            return '—'

        def curl(f, d=210): return vals.get(f, {}).get('Curl',       d)
        def opp(f,  d=0.1): return vals.get(f, {}).get('Opposition', d)
        def abd(f,  d=10):  return vals.get(f, {}).get('Abduction',  d)

        EXT = 200; CLOSE = 225; PINCH = 0.03

        idx_ext  = curl('Index')  < EXT;  idx_curl  = curl('Index')  > CLOSE
        mid_ext  = curl('Middle') < EXT;  mid_curl  = curl('Middle') > CLOSE
        ring_ext = curl('Ring')   < EXT;  ring_curl = curl('Ring')   > CLOSE
        pnk_ext  = curl('Pinky')  < EXT;  pnk_curl  = curl('Pinky') > CLOSE
        thm_ext  = curl('Thumb')  < EXT;  thm_curl  = curl('Thumb') > CLOSE

        four_curled = idx_curl and mid_curl and ring_curl and pnk_curl
        four_ext    = idx_ext  and mid_ext  and ring_ext  and pnk_ext
        idx_pinch   = opp('Index')  < PINCH
        mid_pinch   = opp('Middle') < PINCH

        if four_curled and thm_curl:                                     return 'Fist ✊'
        if four_curled and thm_ext:                                      return 'Thumbs Up 👍'
        if four_ext: return ('Wide Open 🖐️' if abd('Index') > 15 else 'Open ✋')
        if idx_pinch and mid_pinch:                                      return 'Pinch (2-finger) 🤌'
        if idx_pinch:                                                    return 'Pinch 🤌'
        if idx_ext and not mid_ext and not ring_ext and not pnk_ext:     return 'Point ☝️'
        if idx_ext and mid_ext and not ring_ext and not pnk_ext:         return 'Peace ✌️'
        if idx_ext and mid_ext and ring_ext and not pnk_ext:             return 'Three Fingers 🤟'
        if idx_ext and mid_ext and ring_ext and pnk_ext and not thm_ext: return 'Four Fingers 🖖'
        if not idx_ext and not mid_ext and not ring_ext and pnk_ext and thm_ext: return 'Shaka 🤙'
        if four_curled:                                                  return 'Fist (thumb in) ✊'
        return 'Neutral 🤚'


    # ══════════════════════════════════════════════════════════════════════════════
    # GLOBAL BOUNDING BOX  → equal-scale cubic scene
    # Scans every frame to find the tightest cube that fits all tracked data.
    # ══════════════════════════════════════════════════════════════════════════════
    def compute_scene_range(frames_data, padding=0.12):
        """
        Returns three [min, max] ranges (Plotly X/Y/Z) that form a cube,
        so all three axes have identical scale.
        """
        xs, ys, zs = [], [], []
        for fr in frames_data:
            for jlist in (fr.get('bodyJoints', []),
                          fr.get('leftHandJoints',  []),
                          fr.get('rightHandJoints', [])):
                for j in jlist:
                    p = j['position']
                    px, py, pz = u2p(p['x'], p['y'], p['z'])
                    xs.append(px); ys.append(py); zs.append(pz)
            hp = fr.get('RelativeHeadPosition') or fr.get('headPosition', {})
            if hp:
                px, py, pz = u2p(hp['x'], hp['y'], hp['z'])
                xs.append(px); ys.append(py); zs.append(pz)

        cx = (min(xs) + max(xs)) / 2
        cy = (min(ys) + max(ys)) / 2
        cz = (min(zs) + max(zs)) / 2
        half = max(max(xs)-min(xs), max(ys)-min(ys), max(zs)-min(zs)) / 2
        half *= (1 + padding)

        return [cx-half, cx+half], [cy-half, cy+half], [cz-half, cz+half]

    print("Computing bounding box …")
    scene_x, scene_y, scene_z = compute_scene_range(frames_data)
    print(f"  X: {scene_x[0]:.3f} → {scene_x[1]:.3f} m")
    print(f"  Y: {scene_y[0]:.3f} → {scene_y[1]:.3f} m")
    print(f"  Z: {scene_z[0]:.3f} → {scene_z[1]:.3f} m")

    # ══════════════════════════════════════════════════════════════════════════════
    # INITIAL FRAME  (index 0)
    # ══════════════════════════════════════════════════════════════════════════════
    f0 = frames_data[0]

    bmx,  bmy,  bmz,  blx,  bly,  blz  = get_trace_data(f0['bodyJoints'],     BODY_BONES,             BODY_CORE_IDS)
    lmx,  lmy,  lmz,  llx,  lly,  llz  = get_trace_data(f0['leftHandJoints'],  HAND_BONES)
    rmx,  rmy,  rmz,  rlx,  rly,  rlz  = get_trace_data(f0['rightHandJoints'], HAND_BONES)
    blhm, blhy, blhz, blhl, blhly,blhlz= get_trace_data(f0['bodyJoints'],     BODY_LEFT_HAND_BONES,  BODY_LEFT_HAND_IDS)
    brhm, brhy, brhz, brhl, brhly,brhlz= get_trace_data(f0['bodyJoints'],     BODY_RIGHT_HAND_BONES, BODY_RIGHT_HAND_IDS)
    hmx,  hmy,  hmz,  hlx,  hly,  hlz  = get_head_trace_data(f0)

    # initial frame
    lff_z, lff_text, lff_state = get_finger_feature_matrix(
        f0.get('leftFingerFeatures', [])
    )
    rff_z, rff_text, rff_state = get_finger_feature_matrix(
        f0.get('rightFingerFeatures', [])
    )
    l_pose = classify_hand_pose(f0.get('leftFingerFeatures',  []))
    r_pose = classify_hand_pose(f0.get('rightFingerFeatures', []))

    # ══════════════════════════════════════════════════════════════════════════════
    # FIGURE  (make_subplots)
    # ══════════════════════════════════════════════════════════════════════════════
    # Row 1 (62%): 3D scene (colspan=2)
    # Row 2  (8%): Pose text — col1=Left, col2=Right
    # Row 3 (30%): Feature heatmaps
    #
    # Trace index map (16 total):
    #   0  body core markers      (royalblue ●)
    #   1  body core bones        (royalblue —)
    #   2  OVR left  markers      (crimson ●)
    #   3  OVR left  bones        (crimson —)
    #   4  OVR right markers      (seagreen ●)
    #   5  OVR right bones        (seagreen —)
    #   6  body left  markers     (orange ◆)
    #   7  body left  bones       (orange —)
    #   8  body right markers     (purple ◆)
    #   9  body right bones       (purple —)
    #  10  head position marker   (gold ●)   ← NEW
    #  11  head gaze arrow        (gold —)   ← NEW
    #  12  left  pose text
    #  13  right pose text
    #  14  left  heatmap
    #  15  right heatmap

    fig = make_subplots(
        rows=3, cols=2,
        specs=[
            [{'type': 'scene',   'colspan': 2}, None],
            [{'type': 'xy'},                    {'type': 'xy'}],
            [{'type': 'heatmap'},               {'type': 'heatmap'}]
        ],
        row_heights=[0.62, 0.08, 0.30],
        vertical_spacing=0.03,
        column_widths=[0.5, 0.5],
    )

    # ── Body core (0–1) ──────────────────────────────────────────────────────────
    fig.add_trace(go.Scatter3d(x=bmx, y=bmy, z=bmz, mode='markers',
        marker=dict(color='royalblue', size=5),
        name='Body Core', legendgroup='body'), row=1, col=1)
    fig.add_trace(go.Scatter3d(x=blx, y=bly, z=blz, mode='lines',
        line=dict(color='royalblue', width=4),
        name='Body Core Bones', legendgroup='body', showlegend=False), row=1, col=1)

    # ── OVR Left hand (2–3) ──────────────────────────────────────────────────────
    fig.add_trace(go.Scatter3d(x=lmx, y=lmy, z=lmz, mode='markers',
        marker=dict(color='crimson', size=3),
        name='OVR Left Hand', legendgroup='ovr_left'), row=1, col=1)
    fig.add_trace(go.Scatter3d(x=llx, y=lly, z=llz, mode='lines',
        line=dict(color='crimson', width=2),
        name='OVR Left Bones', legendgroup='ovr_left', showlegend=False), row=1, col=1)

    # ── OVR Right hand (4–5) ─────────────────────────────────────────────────────
    fig.add_trace(go.Scatter3d(x=rmx, y=rmy, z=rmz, mode='markers',
        marker=dict(color='seagreen', size=3),
        name='OVR Right Hand', legendgroup='ovr_right'), row=1, col=1)
    fig.add_trace(go.Scatter3d(x=rlx, y=rly, z=rlz, mode='lines',
        line=dict(color='seagreen', width=2),
        name='OVR Right Bones', legendgroup='ovr_right', showlegend=False), row=1, col=1)

    # ── Body Left hand (6–7) ─────────────────────────────────────────────────────
    fig.add_trace(go.Scatter3d(x=blhm, y=blhy, z=blhz, mode='markers',
        marker=dict(color='darkorange', size=5, symbol='diamond',
                    line=dict(color='white', width=0.5)),
        name='Body Left Hand', legendgroup='body_left'), row=1, col=1)
    fig.add_trace(go.Scatter3d(x=blhl, y=blhly, z=blhlz, mode='lines',
        line=dict(color='darkorange', width=3),
        name='Body Left Bones', legendgroup='body_left', showlegend=False), row=1, col=1)

    # ── Body Right hand (8–9) ────────────────────────────────────────────────────
    fig.add_trace(go.Scatter3d(x=brhm, y=brhy, z=brhz, mode='markers',
        marker=dict(color='mediumpurple', size=5, symbol='diamond',
                    line=dict(color='white', width=0.5)),
        name='Body Right Hand', legendgroup='body_right'), row=1, col=1)
    fig.add_trace(go.Scatter3d(x=brhl, y=brhly, z=brhlz, mode='lines',
        line=dict(color='mediumpurple', width=3),
        name='Body Right Bones', legendgroup='body_right', showlegend=False), row=1, col=1)

    # ── Head position + gaze direction (10–11) ← NEW ─────────────────────────────
    fig.add_trace(go.Scatter3d(
        x=hmx, y=hmy, z=hmz, mode='markers',
        marker=dict(
            color='gold', size=12, symbol='circle',
            line=dict(color='darkorange', width=2)
        ),
        name='Head', legendgroup='head'), row=1, col=1)

    fig.add_trace(go.Scatter3d(
        x=hlx, y=hly, z=hlz, mode='lines',
        line=dict(color='gold', width=6),
        name='Head Gaze', legendgroup='head', showlegend=False), row=1, col=1)

    # ── Pose text (12–13) ────────────────────────────────────────────────────────
    fig.add_trace(go.Scatter(x=[0], y=[0], mode='text',
        text=[f'Left:  {l_pose}'],
        textfont=dict(size=20, color='crimson', family='Arial Black'),
        showlegend=False, hoverinfo='skip'), row=2, col=1)
    fig.add_trace(go.Scatter(x=[0], y=[0], mode='text',
        text=[f'Right:  {r_pose}'],
        textfont=dict(size=20, color='darkgreen', family='Arial Black'),
        showlegend=False, hoverinfo='skip'), row=2, col=2)

    # ── Heatmaps (14–15) ─────────────────────────────────────────────────────────
    fig.add_trace(go.Heatmap(
        z=lff_z, text=lff_text,customdata=lff_state, texttemplate='%{text}',
        x=FINGERS, y=FEATURES, colorscale='Viridis', zmin=0, zmax=1,
        colorbar=dict(title='Normalized<br>(per feature)',
                      len=0.28, y=0.13, x=0.51, thickness=14),
        name='Left Features',
        hovertemplate='%{y} – %{x}<br>State: %{customdata}<br>Raw: %{text}<br>Norm: %{z:.2f}<extra>Left</extra>'),
        row=3, col=1)
    fig.add_trace(go.Heatmap(
        z=rff_z, text=rff_text,  customdata=rff_state,texttemplate='%{text}',
        x=FINGERS, y=FEATURES, colorscale='Viridis', zmin=0, zmax=1, showscale=False,
        name='Right Features',
        hovertemplate='%{y} – %{x}<br>State: %{customdata}<br>Raw: %{text}<br>Norm: %{z:.2f}<extra>Right</extra>'),
        row=3, col=2)

    # ══════════════════════════════════════════════════════════════════════════════
    # ANIMATION FRAMES  (16 traces per frame)
    # ══════════════════════════════════════════════════════════════════════════════
    step = 5
    print("Building animation frames …")
    frames = []
    for i in range(0, len(frames_data), step):
        fr = frames_data[i]

        f_bmx,  f_bmy,  f_bmz,  f_blx,  f_bly,  f_blz  = get_trace_data(fr['bodyJoints'],     BODY_BONES,             BODY_CORE_IDS)
        f_lmx,  f_lmy,  f_lmz,  f_llx,  f_lly,  f_llz  = get_trace_data(fr['leftHandJoints'],  HAND_BONES)
        f_rmx,  f_rmy,  f_rmz,  f_rlx,  f_rly,  f_rlz  = get_trace_data(fr['rightHandJoints'], HAND_BONES)
        f_blhm, f_blhy, f_blhz, f_blhl, f_blhly,f_blhlz = get_trace_data(fr['bodyJoints'],     BODY_LEFT_HAND_BONES,  BODY_LEFT_HAND_IDS)
        f_brhm, f_brhy, f_brhz, f_brhl, f_brhly,f_brhlz = get_trace_data(fr['bodyJoints'],     BODY_RIGHT_HAND_BONES, BODY_RIGHT_HAND_IDS)
        f_hmx,  f_hmy,  f_hmz,  f_hlx,  f_hly,  f_hlz  = get_head_trace_data(fr)

        f_lff_z, f_lff_text, f_lff_state = get_finger_feature_matrix(
            fr.get('leftFingerFeatures', [])
        )
        f_rff_z, f_rff_text, f_rff_state = get_finger_feature_matrix(
            fr.get('rightFingerFeatures', [])
        )
        f_l_pose = classify_hand_pose(fr.get('leftFingerFeatures',  []))
        f_r_pose = classify_hand_pose(fr.get('rightFingerFeatures', []))

        frames.append(go.Frame(
            name=str(i),
            traces=list(range(16)),
            data=[
                go.Scatter3d(x=f_bmx,  y=f_bmy,  z=f_bmz),   #  0 body core markers
                go.Scatter3d(x=f_blx,  y=f_bly,  z=f_blz),   #  1 body core bones
                go.Scatter3d(x=f_lmx,  y=f_lmy,  z=f_lmz),   #  2 OVR left markers
                go.Scatter3d(x=f_llx,  y=f_lly,  z=f_llz),   #  3 OVR left bones
                go.Scatter3d(x=f_rmx,  y=f_rmy,  z=f_rmz),   #  4 OVR right markers
                go.Scatter3d(x=f_rlx,  y=f_rly,  z=f_rlz),   #  5 OVR right bones
                go.Scatter3d(x=f_blhm, y=f_blhy, z=f_blhz),  #  6 body left markers
                go.Scatter3d(x=f_blhl, y=f_blhly,z=f_blhlz), #  7 body left bones
                go.Scatter3d(x=f_brhm, y=f_brhy, z=f_brhz),  #  8 body right markers
                go.Scatter3d(x=f_brhl, y=f_brhly,z=f_brhlz), #  9 body right bones
                go.Scatter3d(x=f_hmx,  y=f_hmy,  z=f_hmz),   # 10 head marker
                go.Scatter3d(x=f_hlx,  y=f_hly,  z=f_hlz),   # 11 head gaze arrow
                go.Scatter(text=[f'Left:  {f_l_pose}']),       # 12 pose text
                go.Scatter(text=[f'Right:  {f_r_pose}']),      # 13 pose text
                go.Heatmap(z=f_lff_z, text=f_lff_text, customdata=f_lff_state),  # index 14
                go.Heatmap(z=f_rff_z, text=f_rff_text, customdata=f_rff_state),  # index 15
            ]
        ))

    fig.frames = frames

    # ══════════════════════════════════════════════════════════════════════════════
    # LAYOUT
    # ══════════════════════════════════════════════════════════════════════════════
    _hidden = dict(visible=False, range=[-1, 1])

    fig.update_layout(
        title='OVR Full-Body Skeleton · Hand Pose · Finger Features (equal-scale axes)',
        height=1080,
        legend=dict(title=dict(text='Legend<br><sup>click to toggle</sup>'),
                    itemsizing='constant', tracegroupgap=4),

        # ── 3D scene with EQUAL-SCALE cubic axes ─────────────────────────────────
        scene=dict(
            aspectmode='manual',
            aspectratio=dict(x=1, y=1, z=1),       # enforce 1:1:1 display ratio
            xaxis=dict(title='X (left/right)',    range=scene_x),
            yaxis=dict(title='Z (depth)',         range=scene_y),
            zaxis=dict(title='Y (up)',            range=scene_z),
        ),

        # Row 2 pose-text: hidden axes
        xaxis=dict(**_hidden),  yaxis=dict(**_hidden),
        xaxis2=dict(**_hidden), yaxis2=dict(**_hidden),

        # Row 3 heatmap labels
        xaxis3=dict(title='Finger — Left Hand'),  yaxis3=dict(title='Feature'),
        xaxis4=dict(title='Finger — Right Hand'), yaxis4=dict(title='Feature'),

        annotations=[
            dict(text='Left Hand Features',  xref='paper', yref='paper',
                 x=0.22, y=0.265, showarrow=False, font=dict(size=12, color='gray')),
            dict(text='Right Hand Features', xref='paper', yref='paper',
                 x=0.78, y=0.265, showarrow=False, font=dict(size=12, color='gray')),
        ],
        updatemenus=[dict(
            type='buttons', showactive=False,
            y=0, x=0.05, xanchor='right', yanchor='top',
            buttons=[
                dict(label='▶ Play',  method='animate',
                     args=[None, dict(frame=dict(duration=50, redraw=True),
                                     fromcurrent=True, mode='immediate')]),
                dict(label='⏸ Pause', method='animate',
                     args=[[None], dict(frame=dict(duration=0, redraw=False),
                                       mode='immediate', transition=dict(duration=0))]),
            ]
        )],
        sliders=[dict(
            active=0, yanchor='top', xanchor='left',
            currentvalue=dict(font=dict(size=16), prefix='Frame: ',
                              visible=True, xanchor='right'),
            transition=dict(duration=300, easing='cubic-in-out'),
            pad=dict(b=10, t=50), len=0.9, x=0.1, y=0,
            steps=[dict(
                args=[[str(i)], dict(frame=dict(duration=0, redraw=True),
                                     mode='immediate', transition=dict(duration=0))],
                label=str(i), method='animate'
            ) for i in range(0, len(frames_data), step)]
        )]
    )

    output_file = filename+'ovr_skeleton_plotly.html'
    fig.write_html(output_file)
    print(f'Saved → {output_file}')

# file_path = os.getcwd() + '/DataSet/Pilot/Trial_Second_Obj_Cross_Move _L_20260413_082058.json'
file_path = os.getcwd()+'/DataSet/Pilot'
for fp in os.listdir(file_path):
    plotly_draw(file_path+'/'+fp,fp)