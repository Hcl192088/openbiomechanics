#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
D:\baseball\pitching\obp\baseball_pitching_env\Scripts\python.exe D:\baseball\pitching\obp\baseball_pitching\code\py\interactive_regression.py
Interactive Regression Web Tool with C3D Animation Viewer

Starts a local HTTP server that serves an interactive scatter-plot regression
chart.  Click any data-point to generate and view a 3D pitching-motion GIF
from the matching C3D file.  Temp GIF files are auto-deleted when the viewer
popup is closed; the temp directory is wiped on server shutdown.
"""

import os
import sys
import json
import threading
import webbrowser
import shutil
from http.server import HTTPServer, SimpleHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
from pathlib import Path

import pandas as pd
import numpy as np

# Force non-interactive backend BEFORE pyplot import
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# ──────────────────────────────────────────────────────────────────────────────
# Skeleton connections (matching the OBP marker set)
# ──────────────────────────────────────────────────────────────────────────────
SKELETON_CONNECTIONS = [
    ('C7','CLAV'),('CLAV','STRN'),('STRN','T10'),
    ('T10','LASI'),('T10','RASI'),('LASI','RASI'),
    ('LASI','LPSI'),('RASI','RPSI'),('LPSI','RPSI'),
    ('C7','RBAK'),('LFHD','RFHD'),('LBHD','RBHD'),
    ('LFHD','LBHD'),('RFHD','RBHD'),
    ('CLAV','RSHO'),('RSHO','RUPA'),('RUPA','RELB'),
    ('RELB','RMELB'),('RMELB','RFRM'),('RFRM','RWRA'),
    ('RFRM','RWRB'),('RWRA','RWRB'),('RWRA','RFIN'),
    ('CLAV','LSHO'),('LSHO','LUPA'),('LUPA','LELB'),
    ('LELB','LMELB'),('LMELB','LFRM'),('LFRM','LWRA'),
    ('LFRM','LWRB'),('LWRA','LWRB'),('LWRA','LFIN'),
    ('RASI','RTHI'),('RTHI','RKNE'),('RKNE','RMKNE'),
    ('RMKNE','RTIB'),('RTIB','RANK'),('RANK','RMANK'),
    ('RMANK','RHEE'),('RANK','RTOE'),('RHEE','RTOE'),
    ('LASI','LTHI'),('LTHI','LKNE'),('LKNE','LMKNE'),
    ('LMKNE','LTIB'),('LTIB','LANK'),('LANK','LMANK'),
    ('LMANK','LHEE'),('LANK','LTOE'),('LHEE','LTOE'),
]

# ──────────────────────────────────────────────────────────────────────────────
# Variable descriptions
# ──────────────────────────────────────────────────────────────────────────────
VAR_DESC = {
    "pitch_speed_mph": "Pitch Speed (mph)",
    "height_cm": "Height (cm)",
    "weight_kg": "Weight (kg)",
    "max_shoulder_internal_rotational_velo": "Max Shoulder Internal Rotational Velo (deg/s)",
    "max_elbow_extension_velo": "Max Elbow Extension Velo (deg/s)",
    "max_torso_rotational_velo": "Max Torso Rotational Velo (deg/s)",
    "torso_velo_x_max": "Max Torso Flexion Velo (deg/s) [Sign Corrected]",
    "max_rotation_hip_shoulder_separation": "Max Hip-Shoulder Separation (deg)",
    "max_elbow_flexion": "Max Elbow Flexion (deg)",
    "max_shoulder_external_rotation": "Max Shoulder External Rotation (deg)",
    "elbow_flexion_fp": "Elbow Flexion @ FP (deg)",
    "elbow_pronation_fp": "Elbow Pronation @ FP (deg)",
    "rotation_hip_shoulder_separation_fp": "Hip-Shoulder Separation @ FP (deg)",
    "shoulder_horizontal_abduction_fp": "Shoulder Horizontal Abduction @ FP (deg)",
    "shoulder_abduction_fp": "Shoulder Abduction @ FP (deg)",
    "shoulder_external_rotation_fp": "Shoulder External Rotation @ FP (deg)",
    "lead_knee_extension_angular_velo_fp": "Lead Knee Extension Angular Velo @ FP (deg/s)",
    "lead_knee_extension_angular_velo_br": "Lead Knee Extension Angular Velo @ BR (deg/s)",
    "lead_knee_extension_angular_velo_max": "Lead Knee Extension Angular Velo Max (deg/s)",
    "torso_anterior_tilt_fp": "Torso Anterior Tilt @ FP (deg)",
    "torso_lateral_tilt_fp": "Torso Lateral Tilt @ FP (deg)",
    "torso_rotation_fp": "Torso Rotation @ FP (deg)",
    "pelvis_anterior_tilt_fp": "Pelvis Anterior Tilt @ FP (deg)",
    "pelvis_lateral_tilt_fp": "Pelvis Lateral Tilt @ FP (deg)",
    "pelvis_rotation_fp": "Pelvis Rotation @ FP (deg)",
    "max_cog_velo_x": "Max COG Velo X (m/s)",
    "torso_rotation_min": "Torso Rotation Min / Counter-Rotation (deg)",
    "max_pelvis_rotational_velo": "Max Pelvis Rotational Velo (deg/s)",
    "glove_shoulder_horizontal_abduction_fp": "Glove Shoulder Horizontal Abduction @ FP (deg)",
    "glove_shoulder_abduction_fp": "Glove Shoulder Abduction @ FP (deg)",
    "glove_shoulder_external_rotation_fp": "Glove Shoulder External Rotation @ FP (deg)",
    "glove_shoulder_abduction_mer": "Glove Shoulder Abduction @ MER (deg)",
    "elbow_flexion_mer": "Elbow Flexion @ MER (deg)",
    "torso_anterior_tilt_mer": "Torso Anterior Tilt @ MER (deg)",
    "torso_lateral_tilt_mer": "Torso Lateral Tilt @ MER (deg)",
    "torso_rotation_mer": "Torso Rotation @ MER (deg)",
    "elbow_varus_moment": "Elbow Varus Moment (Nm)",
    "elbow_varus_moment_normalized": "Elbow Varus Moment (%BW*H)",
    "elbow_varus_moment_norm_bw": "Elbow Varus Moment (Nm/kg)",
    "shoulder_internal_rotation_moment": "Shoulder Internal Rotation Moment (Nm)",
    "torso_anterior_tilt_br": "Torso Anterior Tilt @ BR (deg)",
    "torso_lateral_tilt_br": "Torso Lateral Tilt @ BR (deg)",
    "torso_rotation_br": "Torso Rotation @ BR (deg)",
    "lead_knee_extension_from_fp_to_br": "Lead Knee Extension FP->BR (deg)",
    "cog_velo_pkh": "COG Velo @ PKH (m/s)",
    "stride_length": "Stride Length (%BH)",
    "stride_angle": "Stride Angle (deg)",
    "arm_slot": "Arm Slot (deg)",
    "timing_peak_torso_to_peak_pelvis_rot_velo": "Timing Peak Torso to Peak Pelvis Rot Velo (s)",
    "max_shoulder_horizontal_abduction": "Max Shoulder Horizontal Abduction (deg)",
    "shoulder_transfer_fp_br": "Shoulder Transfer FP->BR (J)",
    "shoulder_generation_fp_br": "Shoulder Generation FP->BR (J)",
    "shoulder_absorption_fp_br": "Shoulder Absorption FP->BR (J)",
    "elbow_transfer_fp_br": "Elbow Transfer FP->BR (J)",
    "elbow_generation_fp_br": "Elbow Generation FP->BR (J)",
    "elbow_absorption_fp_br": "Elbow Absorption FP->BR (J)",
    "lead_hip_transfer_fp_br": "Lead Hip Transfer FP->BR (J)",
    "lead_hip_generation_fp_br": "Lead Hip Generation FP->BR (J)",
    "lead_hip_absorption_fp_br": "Lead Hip Absorption FP->BR (J)",
    "lead_knee_transfer_fp_br": "Lead Knee Transfer FP->BR (J)",
    "lead_knee_generation_fp_br": "Lead Knee Generation FP->BR (J)",
    "lead_knee_absorption_fp_br": "Lead Knee Absorption FP->BR (J)",
    "rear_hip_transfer_pkh_fp": "Rear Hip Transfer PKH->FP (J)",
    "rear_hip_generation_pkh_fp": "Rear Hip Generation PKH->FP (J)",
    "rear_hip_absorption_pkh_fp": "Rear Hip Absorption PKH->FP (J)",
    "rear_knee_transfer_pkh_fp": "Rear Knee Transfer PKH->FP (J)",
    "rear_knee_generation_pkh_fp": "Rear Knee Generation PKH->FP (J)",
    "rear_knee_absorption_pkh_fp": "Rear Knee Absorption PKH->FP (J)",
    "pelvis_lumbar_transfer_fp_br": "Pelvis Lumbar Transfer FP->BR (J)",
    "thorax_distal_transfer_fp_br": "Thorax Distal Transfer FP->BR (J)",
    "rear_grf_x_max": "Rear GRF X Max (N)",
    "rear_grf_y_max": "Rear GRF Y Max (N)",
    "rear_grf_z_max": "Rear GRF Z Max (N)",
    "rear_grf_mag_max": "Rear GRF Magnitude Max (N)",
    "rear_grf_angle_at_max": "Rear GRF Angle @ Max (deg)",
    "lead_grf_x_max": "Lead GRF X Max (N)",
    "lead_grf_y_max": "Lead GRF Y Max (N)",
    "lead_grf_z_max": "Lead GRF Z Max (N)",
    "lead_grf_mag_max": "Lead GRF Magnitude Max (N)",
    "lead_grf_angle_at_max": "Lead GRF Angle @ Max (deg)",
    "peak_rfd_rear": "Peak RFD Rear (N/s)",
    "peak_rfd_lead": "Peak RFD Lead (N/s)",
    "max_rear_hip_internal_rotation_velo": "Max Rear Hip Internal Rotation Velo (deg/s)",
    "max_rear_hip_flexion": "Max Rear Hip Flexion (deg)",
    "max_rear_hip_external_rotation_velo": "Max Rear Hip External Rotation Velo (deg/s)",
    "max_rear_hip_rotation_velo_abs": "Max Rear Hip Rotation Velo Abs (deg/s)",
    "hss_timing_percent": "HSS Peak Timing (% FP to BR)",
    "shoulder_linear_velocity": "Shoulder Forward Velocity (m/s)",
    "pelvis_linear_velocity": "Pelvis Forward Velocity (m/s)",
    "thorax_linear_velocity": "Thorax Forward Velocity (m/s)",
    "centerofmass_linear_velocity": "Center of Mass Forward Velocity (m/s)",
    "lead_grf_mag": "Lead Leg GRF Magnitude (N)",
    "lead_knee_extension_velo": "Lead Knee Extension Velocity (deg/s)",
    "rear_foot_displacement_from_fp": "Rear Foot Displacement From FP (m)",
    "rear_foot_displacement_fp_br": "Rear Foot Displacement FP->BR (m)",
}

SIGN_DESC = {
    # Joint angles / angular velocities. Conventions follow baseball_pitching/README.md.
    "wrist_angle_x": "Extension (+)/Flexion (-)",
    "wrist_angle_y": "Ulnar (+)/Radial (-) Deviation",
    "elbow_angle_x": "Flexion (+)/Extension (-)",
    "elbow_angle_z": "Pronation (+)/Supination (-)",
    "shoulder_angle_x": "Horizontal Ab (+)/Adduction (-)",
    "shoulder_angle_y": "Add (+)/Abduction (-)",
    "shoulder_angle_z": "External (+)/Internal (-) Rotation",
    "pelvis_angle_x": "Anterior (+)/Posterior (-) Tilt",
    "pelvis_angle_y": "Throwing Side (+)/Glove Side (-) Hip Hike",
    "pelvis_angle_z": "Axial Rotation Towards (+)/Away (-) from Home Plate",
    "torso_angle_x": "Flexion (+)/Extension (-)",
    "torso_angle_y": "Glove Side (+)/Throwing Side (-) Lateral Flexion",
    "torso_angle_z": "Axial Rotation Towards (+)/Away (-) from Home Plate",
    "torso_pelvis_angle_x": "Extension (+)/Flexion (-)",
    "torso_pelvis_angle_y": "Glove Side (+)/Throwing Side (-) Lateral Flexion",
    "torso_pelvis_angle_z": "Hip-Shoulder Separation (+)/Closing (-)",
    "rear_hip_angle_x": "Extension (+)/Flexion (-)",
    "rear_hip_angle_y": "Ab (+)/Adduction (-)",
    "rear_hip_angle_z": "External (+)/Internal (-) Rotation",
    "lead_hip_angle_x": "Extension (+)/Flexion (-)",
    "lead_hip_angle_y": "Ab (+)/Adduction (-)",
    "lead_hip_angle_z": "External (+)/Internal (-) Rotation",
    "rear_knee_angle_x": "Flexion (+)/Extension (-)",
    "lead_knee_angle_x": "Flexion (+)/Extension (-)",
    "rear_ankle_angle_x": "Dorsi (+)/Plantar (-) Flexion",
    "rear_ankle_angle_y": "Ab (+)/Adduction (-)",
    "rear_ankle_angle_z": "Inversion (+)/Eversion (-)",
    "lead_ankle_angle_x": "Dorsi (+)/Plantar (-) Flexion",
    "lead_ankle_angle_y": "Ab (+)/Adduction (-)",
    "lead_ankle_angle_z": "Inversion (+)/Eversion (-)",

    # Common POI fields that are often plotted without the full-signal base name.
    "shoulder_horizontal_abduction_fp": "Horizontal Ab (+)/Adduction (-)",
    "max_shoulder_horizontal_abduction": "Horizontal Ab (+)/Adduction (-)",
    "shoulder_abduction_fp": "Add (+)/Abduction (-)",
    "shoulder_external_rotation_fp": "External (+)/Internal (-) Rotation",
    "max_shoulder_external_rotation": "External (+)/Internal (-) Rotation",
    "torso_anterior_tilt_fp": "Flexion (+)/Extension (-)",
    "torso_anterior_tilt_mer": "Flexion (+)/Extension (-)",
    "torso_anterior_tilt_br": "Flexion (+)/Extension (-)",
    "torso_lateral_tilt_fp": "Glove Side (+)/Throwing Side (-) Lateral Flexion",
    "torso_lateral_tilt_mer": "Glove Side (+)/Throwing Side (-) Lateral Flexion",
    "torso_lateral_tilt_br": "Glove Side (+)/Throwing Side (-) Lateral Flexion",
    "torso_rotation_fp": "Axial Rotation Towards (+)/Away (-) from Home Plate",
    "torso_rotation_mer": "Axial Rotation Towards (+)/Away (-) from Home Plate",
    "torso_rotation_br": "Axial Rotation Towards (+)/Away (-) from Home Plate",
    "pelvis_anterior_tilt_fp": "Anterior (+)/Posterior (-) Tilt",
    "pelvis_lateral_tilt_fp": "Throwing Side (+)/Glove Side (-) Hip Hike",
    "pelvis_rotation_fp": "Axial Rotation Towards (+)/Away (-) from Home Plate",
    "rotation_hip_shoulder_separation_fp": "Hip-Shoulder Separation (+)/Closing (-)",
    "max_rotation_hip_shoulder_separation": "Hip-Shoulder Separation (+)/Closing (-)",
    "max_rear_hip_flexion": "Extension (+)/Flexion (-)",
}

# ──────────────────────────────────────────────────────────────────────────────
# C3D -> GIF generation
# ──────────────────────────────────────────────────────────────────────────────
_mpl_lock = threading.Lock()


def _marker_idx(labels, name):
    for i, lbl in enumerate(labels):
        s = lbl.decode().strip() if isinstance(lbl, bytes) else str(lbl).strip()
        if s == name:
            return i
    return None


def generate_pitch_gif(c3d_path, output_path, skip=4):
    """Render a skeleton-connected 3D pitching animation and save as GIF."""
    import ezc3d
    c = ezc3d.c3d(str(c3d_path))
    pts = c['data']['points']                 # (4, n_markers, n_frames)
    n_f = pts.shape[2]
    fps = c['header']['points']['frame_rate']
    labels = c['parameters']['POINT']['LABELS']['value']

    midx = {}
    for name in {m for pair in SKELETON_CONNECTIONS for m in pair}:
        idx = _marker_idx(labels, name)
        if idx is not None:
            midx[name] = idx

    # global bounds
    ok = (pts[0] != 0) & ~np.isnan(pts[0])
    if np.any(ok):
        vals = [pts[d][ok] for d in range(3)]
        lo = [float(np.nanmin(v)) for v in vals]
        hi = [float(np.nanmax(v)) for v in vals]
        mid = [(a + b) / 2 for a, b in zip(lo, hi)]
        half = max(b - a for a, b in zip(lo, hi)) / 2 * 1.3
    else:
        mid, half = [0, 0, 0], 1000

    # Pre-build valid skeleton pairs (only pairs where BOTH markers exist)
    skel_pairs = []
    for m1, m2 in SKELETON_CONNECTIONS:
        if m1 in midx and m2 in midx:
            skel_pairs.append((midx[m1], midx[m2]))

    with _mpl_lock:
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection='3d')
        fig.suptitle(f'Pitching Motion - {Path(c3d_path).name}', fontsize=11)
        ttl = ax.set_title(f'Frame 0 / {n_f}')

        # Only skeleton lines – no scatter (much faster)
        lines = []
        for i1, i2 in skel_pairs:
            a, b = pts[0, i1, 0], pts[0, i2, 0]
            if a != 0 and b != 0 and not np.isnan(a) and not np.isnan(b):
                ln, = ax.plot(
                    [pts[0, i1, 0], pts[0, i2, 0]],
                    [-pts[1, i1, 0], -pts[1, i2, 0]],
                    [pts[2, i1, 0], pts[2, i2, 0]],
                    'b-', lw=2, alpha=0.8)
            else:
                ln, = ax.plot([0, 0], [0, 0], [0, 0], 'b-', lw=2, alpha=0)
            lines.append((ln, i1, i2))

        # Joint dots – only unique skeleton joints, not all markers
        joint_idx = sorted({i for pair in skel_pairs for i in pair})
        jx = [pts[0, j, 0] for j in joint_idx]
        jy = [-pts[1, j, 0] for j in joint_idx]
        jz = [pts[2, j, 0] for j in joint_idx]
        joints_scat = ax.scatter(jx, jy, jz, c='red', s=15, alpha=0.7,
                                 edgecolors='none', depthshade=False)

        ax.set_xlim([mid[0] - half, mid[0] + half])
        ax.set_ylim([-mid[1] - half, -mid[1] + half])
        ax.set_zlim([mid[2] - half, mid[2] + half])
        ax.set_xlabel('X (mm)')
        ax.set_ylabel('Y (mm)')
        ax.set_zlabel('Z (mm)')
        ax.view_init(elev=10, azim=-90)  # side view: throw goes RIGHT on screen

        def _upd(frame):
            # Update skeleton lines
            for ln, i1, i2 in lines:
                a, b = pts[0, i1, frame], pts[0, i2, frame]
                if a != 0 and b != 0 and not np.isnan(a) and not np.isnan(b):
                    ln.set_data([pts[0, i1, frame], pts[0, i2, frame]],
                                [-pts[1, i1, frame], -pts[1, i2, frame]])
                    ln.set_3d_properties([pts[2, i1, frame], pts[2, i2, frame]])
                    ln.set_alpha(0.8)
                else:
                    ln.set_alpha(0)
            # Update joint dots
            jx = [pts[0, j, frame] for j in joint_idx]
            jy = [-pts[1, j, frame] for j in joint_idx]
            jz = [pts[2, j, frame] for j in joint_idx]
            joints_scat._offsets3d = (jx, jy, jz)
            ttl.set_text(f'Frame {frame} / {n_f}')
            return [joints_scat] + [l for l, _, _ in lines] + [ttl]

        ani = animation.FuncAnimation(
            fig, _upd,
            frames=range(0, n_f, skip),
            interval=(1000 / fps) * skip,
            blit=False)
        ani.save(str(output_path),
                 writer=animation.PillowWriter(fps=max(1, int(fps / skip))),
                 dpi=80)
        plt.close(fig)


# ──────────────────────────────────────────────────────────────────────────────
# HTTP server
# ──────────────────────────────────────────────────────────────────────────────
_CFG = {'c3d_map': {}, 'temp': Path(), 'html': ''}
CACHE_VERSION = 2


def _file_sig(path):
    p = Path(path)
    if not p.exists():
        return None
    st = p.stat()
    return {'path': str(p), 'mtime_ns': st.st_mtime_ns, 'size': st.st_size}


def _cache_signature(root, paths):
    return {
        'version': CACHE_VERSION,
        'inputs': {name: _file_sig(path) for name, path in paths.items()},
    }

try:
    from http.server import ThreadingHTTPServer
except ImportError:
    import socketserver
    class ThreadingHTTPServer(socketserver.ThreadingMixIn, HTTPServer):
        daemon_threads = True


class _Handler(SimpleHTTPRequestHandler):

    def _json(self, obj):
        def _clean(o):
            if isinstance(o, (float, np.float32, np.float64)):
                if np.isnan(o) or np.isinf(o): return None
                return float(o)
            if isinstance(o, list): return [_clean(x) for x in o]
            if isinstance(o, dict): return {k: _clean(v) for k, v in o.items()}
            return o
        try:
            body = json.dumps(_clean(obj)).encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except Exception as e:
            sys.stderr.write(f"JSON Error: {e}\n")
            self.send_error(500, str(e))

    def _get_motion_data(self, c3d_path):
        import ezc3d
        c = ezc3d.c3d(str(c3d_path))
        pts = c['data']['points']
        labels = c['parameters']['POINT']['LABELS']['value']
        labels = [l.decode().strip() if isinstance(l, bytes) else str(l).strip() for l in labels]
        
        # Determine scale based on point units
        try:
            units_param = c['parameters']['POINT']['UNITS']['value']
            unit_str = units_param[0].decode().strip() if isinstance(units_param[0], bytes) else str(units_param[0]).strip()
            scale = 1000.0 if unit_str == 'm' else 1.0
        except Exception:
            scale = 1000.0  # Default to scaling if missing and values are tiny, but let's assume 'm' as fallback if error
            
        needed = {m for pair in SKELETON_CONNECTIONS for m in pair}
        indices = {lbl: i for i, lbl in enumerate(labels) if lbl in needed}
        
        n_frames = pts.shape[2]
        fps = float(c['header']['points']['frame_rate'])
        first_frame = c['header']['points']['first_frame']
        
        # Calculate timestamps for each frame
        times = [(first_frame + f - 1) / fps for f in range(n_frames)]
        
        motion = []
        for f in range(n_frames):
            frame_data = {}
            for lbl, idx in indices.items():
                val = pts[:3, idx, f]
                if not np.any(val == 0) and not np.any(np.isnan(val)):
                    # C3D (X, Y, Z-up) to Three.js (X=X, Y=Z, Z=-Y)
                    # Negating Y (val[1]) to fix mirroring results in right-handed space
                    frame_data[lbl] = [float(val[0]) * scale, float(val[2]) * scale, -float(val[1]) * scale]
            motion.append(frame_data)
            
        return {
            'metadata': {
                'fps': fps,
                'n_frames': n_frames,
                'first_frame': first_frame,
                'times': times,
                'connections': SKELETON_CONNECTIONS
            },
            'frames': motion
        }

    def do_GET(self):
        try:
            self._do_GET_impl()
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.send_error(500, str(e))

    def _do_GET_impl(self):
        p = urlparse(self.path)

        if p.path == '/':
            body = _CFG['html'].encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', len(body))
            self.end_headers()
            self.wfile.write(body)

        elif p.path == '/api/motion_data':
            qs = parse_qs(p.query)
            sp = qs.get('sp', [None])[0]
            if not sp or sp not in _CFG['c3d_map']:
                self._json({'error': f'No C3D file for {sp}'})
                return
            try:
                data = self._get_motion_data(_CFG['c3d_map'][sp])
                self._json(data)
            except Exception as e:
                import traceback
                traceback.print_exc()
                self._json({'error': str(e)})

        elif p.path == '/api/generate':
            qs = parse_qs(p.query)
            sp = qs.get('sp', [None])[0]
            if not sp or sp not in _CFG['c3d_map']:
                self._json({'error': f'No C3D file for {sp}'})
                return
            gif_name = f'{sp}.gif'
            gif_path = _CFG['temp'] / gif_name
            if not gif_path.exists():
                try:
                    generate_pitch_gif(_CFG['c3d_map'][sp], gif_path)
                except Exception as e:
                    self._json({'error': str(e)})
                    return
            self._json({'file': gif_name})

        elif p.path == '/api/timeseries':
            qs = parse_qs(p.query)
            sp = qs.get('sp', [None])[0]
            metric = qs.get('metric', [None])[0]
            
            # Find which dataset contains the metric
            df = None
            if 'ja_data' in _CFG and metric in _CFG['ja_data'].columns:
                df = _CFG['ja_data']
            elif 'jv_data' in _CFG and metric in _CFG['jv_data'].columns:
                df = _CFG['jv_data']
            elif 'ef_data' in _CFG and metric in _CFG['ef_data'].columns:
                df = _CFG['ef_data']
            elif 'fm_data' in _CFG and metric in _CFG['fm_data'].columns:
                df = _CFG['fm_data']
            elif 'lk_data' in _CFG and metric in _CFG['lk_data'].columns:
                df = _CFG['lk_data']
            elif 'fp_data' in _CFG and metric in _CFG['fp_data'].columns:
                df = _CFG['fp_data']
            elif 'derived_ts_data' in _CFG and metric in _CFG['derived_ts_data'].columns:
                df = _CFG['derived_ts_data']

            if not sp or df is None:
                self._json({'error': f'No data for metric {metric}' if sp else 'No pitch specified'})
                return
                
            # Ensure sp is string for comparison if the CSV was loaded as objects
            pitch_df = df[df['session_pitch'].astype(str) == str(sp)].sort_values('time')
            if pitch_df.empty:
                self._json({'error': f'Pitch {sp} not found'})
                return
            
            absolute_fp = _CFG.get('visual_fp_map', {}).get(str(sp))
            res = {
                'time': pitch_df['time'].tolist(),
                'events': {
                    'fp': absolute_fp if absolute_fp else (pitch_df['fp_100_time'].iloc[0] if 'fp_100_time' in pitch_df.columns else None),
                    'mer': pitch_df['MER_time'].iloc[0] if 'MER_time' in pitch_df.columns else None,
                    'br': pitch_df['BR_time'].iloc[0] if 'BR_time' in pitch_df.columns else None
                }
            }
            # Handle potential NaNs in value list
            res['value'] = [None if (isinstance(v, float) and np.isnan(v)) else v for v in pitch_df[metric].tolist()]
            self._json(res)

        elif p.path.startswith('/temp/'):
            fname = p.path.split('/')[-1].split('?')[0]
            fp = _CFG['temp'] / fname
            if fp.exists():
                data = fp.read_bytes()
                self.send_response(200)
                self.send_header('Content-Type', 'image/gif')
                self.send_header('Content-Length', len(data))
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                self.wfile.write(data)
            else:
                self.send_error(404)

        elif p.path == '/api/delete':
            qs = parse_qs(p.query)
            fname = qs.get('file', [None])[0]
            if fname:
                fp = _CFG['temp'] / fname
                if fp.exists():
                    try:
                        fp.unlink()
                    except OSError:
                        pass
            self._json({'ok': True})

        else:
            self.send_error(404)

    def log_message(self, format, *args):
        # Optional: Log to terminal for easier debugging
        sys.stderr.write("%s - - [%s] %s\n" % (self.address_string(), self.log_date_time_string(), format%args))


# ──────────────────────────────────────────────────────────────────────────────
# HTML builder
# ──────────────────────────────────────────────────────────────────────────────
def _build_html(data_json, cols_json, desc_json, sign_json, ht_json, sp_json,
                c3d_json, ja_cols_json, jv_cols_json, ef_cols_json, fm_cols_json,
                lk_cols_json, fp_cols_json, derived_cols_json, n_total, n_under6, throws_json):
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Baseball Pitching - Interactive Regression Tool</title>
<style>
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  html, body {{
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    background: #0f1117;
    color: #e0e0e0;
    height: 100%;
    overflow: hidden;
  }}
  :root {{ --top-h: 120px; }}
  .header {{
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
    padding: 12px 24px;
    border-bottom: 2px solid #e94560;
    display: flex;
    align-items: center;
    gap: 16px;
  }}
  .header h1 {{ font-size: 20px; color: #fff; font-weight: 600; }}
  .header .badge {{
    background: #e94560; color: #fff; padding: 4px 12px;
    border-radius: 12px; font-size: 12px; font-weight: 600;
  }}
  .controls {{
    background: #1a1a2e; padding: 10px 24px;
    display: flex; gap: 20px; align-items: center; flex-wrap: wrap;
    border-bottom: 1px solid #2a2a4a;
  }}
  .control-group {{ display: flex; flex-direction: column; gap: 6px; }}
  .control-group label {{
    font-size: 12px; color: #8888aa; text-transform: uppercase;
    letter-spacing: 1px; font-weight: 600;
  }}
  select {{
    background: #0f1117; color: #e0e0e0; border: 1px solid #3a3a5a;
    border-radius: 6px; padding: 10px 14px; font-size: 14px;
    min-width: 300px; cursor: pointer; transition: border-color 0.2s;
  }}
  select:hover {{ border-color: #e94560; }}
  select:focus {{ outline: none; border-color: #e94560;
    box-shadow: 0 0 0 3px rgba(233,69,96,0.2); }}
  .btn {{
    background: #e94560; color: white; border: none; padding: 10px 24px;
    border-radius: 6px; font-size: 14px; font-weight: 600;
    cursor: pointer; transition: all 0.2s;
  }}
  .btn:hover {{ background: #c73652; transform: translateY(-1px); }}
  .btn-secondary {{
    background: transparent; border: 1px solid #3a3a5a; color: #8888aa;
  }}
  .btn-secondary:hover {{ background: #1a1a2e; border-color: #e94560; color: #e0e0e0; }}
  .btn-filter {{
    background: transparent; border: 1px solid #3a3a5a; color: #8888aa;
    padding: 10px 18px; border-radius: 6px; font-size: 13px;
    font-weight: 600; cursor: pointer; transition: all 0.2s;
  }}
  .btn-filter:hover {{ border-color: #60a5fa; color: #e0e0e0; }}
  .btn-filter.active {{
    background: #1e3a5f; border-color: #60a5fa; color: #60a5fa;
  }}
  .mode-toggle {{
    background: #1a1a2e; border: 1px solid #3a3a5a; border-radius: 6px;
    display: flex; overflow: hidden;
  }}
  .mode-btn {{
    padding: 10px 16px; border: none; background: none; color: #8888aa;
    font-size: 13px; font-weight: 600; cursor: pointer; transition: all 0.2s;
  }}
  .mode-btn.active {{ background: #e94560; color: #fff; }}
  .adv-controls {{ display: none; gap: 8px; align-items: center; }}
  .main {{
    display: flex; padding: 16px 24px; gap: 20px;
    overflow: hidden;
  }}
  .chart-area {{
    flex: 1; background: #1a1a2e; border-radius: 12px;
    padding: 20px; position: relative; min-height: 0;
  }}
  canvas {{ border-radius: 8px; display: block; }}
  .stats-panel {{
    width: 300px; display: flex; flex-direction: column; gap: 12px;
    overflow-y: auto; min-height: 0;
  }}
  .stat-card {{
    background: #1a1a2e; border-radius: 10px; padding: 14px 16px;
    border-left: 3px solid #e94560; flex-shrink: 0;
  }}
  .stat-card h3 {{
    font-size: 11px; color: #8888aa; text-transform: uppercase;
    letter-spacing: 1px; margin-bottom: 8px;
  }}
  .stat-row {{
    display: flex; justify-content: space-between; padding: 4px 0;
    border-bottom: 1px solid #2a2a4a;
  }}
  .stat-row:last-child {{ border-bottom: none; }}
  .stat-label {{ color: #8888aa; font-size: 13px; }}
  .stat-value {{ color: #fff; font-weight: 600; font-size: 13px; }}
  .stat-value.positive {{ color: #4ade80; }}
  .stat-value.negative {{ color: #f87171; }}
  .stat-value.highlight {{ color: #e94560; font-size: 20px; }}
  .equation {{
    background: #0f1117; padding: 12px; border-radius: 8px;
    font-family: 'Courier New', monospace; font-size: 14px;
    color: #60a5fa; text-align: center; margin-top: 8px;
  }}
  .n-info {{ text-align: center; color: #6b7280; font-size: 12px; margin-top: 8px; }}
  .interp {{
    background: #1a1a2e; border-radius: 10px; padding: 14px 16px;
    border-left: 3px solid #60a5fa; flex-shrink: 0;
  }}
  .interp h3 {{
    font-size: 12px; color: #8888aa; text-transform: uppercase;
    letter-spacing: 1px; margin-bottom: 8px;
  }}
  .interp p {{ color: #c0c0d0; font-size: 13px; line-height: 1.6; }}
  .strength-bar {{
    height: 6px; background: #2a2a4a; border-radius: 3px;
    margin: 10px 0; overflow: hidden;
  }}
  .strength-fill {{ height: 100%; border-radius: 3px; transition: width 0.5s ease; }}

  /* ── Tooltip ─────────────────────────────────── */
  .tooltip {{
    position: fixed; display: none; background: #1a1a2e;
    border: 1px solid #e94560; border-radius: 8px;
    padding: 8px 12px; font-size: 12px; color: #e0e0e0;
    pointer-events: none; z-index: 500; white-space: nowrap;
    box-shadow: 0 4px 12px rgba(0,0,0,0.4);
  }}
  .tooltip .sp {{ color: #e94560; font-weight: 700; }}
  .tooltip .hint {{ color: #60a5fa; font-size: 11px; margin-top: 4px; }}

  /* ── Modal overlay ───────────────────────────── */
  .modal {{
    display: none; position: fixed; top: 0; left: 0;
    width: 100%; height: 100%;
    background: rgba(0,0,0,0.85); z-index: 1000;
    justify-content: center; align-items: center;
  }}
  .modal-content {{
    background: #1a1a2e; border-radius: 16px;
    max-width: 95vw; max-height: 95vh; overflow: auto;
    border: 1px solid #3a3a5a;
    box-shadow: 0 20px 60px rgba(0,0,0,0.5);
  }}
  .modal-header {{
    display: flex; justify-content: space-between; align-items: center;
    padding: 16px 24px; border-bottom: 1px solid #2a2a4a;
  }}
  .modal-header h2 {{ font-size: 16px; color: #fff; }}
  .close-btn {{
    background: none; border: none; color: #888; font-size: 28px;
    cursor: pointer; padding: 0 8px; transition: color 0.2s;
  }}
  .close-btn:hover {{ color: #e94560; }}
  .modal-body {{
    padding: 20px; display: flex; gap: 20px;
    align-items: flex-start; justify-content: center;
  }}
  .modal-viz {{ flex: 1; display: flex; flex-direction: column; gap: 16px; align-items: center; }}
  .modal-viz img {{ max-width: 100%; border-radius: 8px; }}
  .ts-container {{ width: 100%; background: #0f1117; padding: 12px; border-radius: 8px; border: 1px solid #2a2a4a; }}
  .ts-container h4 {{ font-size: 12px; color: #888; margin-bottom: 8px; text-transform: uppercase; }}
  #tsCanvas {{ width: 100%; height: 180px; }}
  #tsWrapper.overlay-mode #playbackControls {{
    position: absolute; bottom: 0; left: 0; right: 0; z-index: 10;
    background: rgba(22, 33, 62, 0.88); backdrop-filter: blur(8px);
    border-radius: 0 0 8px 8px; border-top: 1px solid rgba(42,42,74,0.6);
  }}
  #tsWrapper.overlay-mode .ts-container {{
    padding-bottom: 65px;
  }}
  #tsFrameIndicator {{
    position: absolute; width: 2px; top: 30px; bottom: 8px;
    background: #e94560; pointer-events: none; display: none;
    z-index: 5; opacity: 0.8;
  }}

  /* ── Spinner ─────────────────────────────────── */
  .spinner {{
    display: flex; flex-direction: column;
    align-items: center; gap: 16px; padding: 40px;
  }}
  .spinner-ring {{
    width: 48px; height: 48px; border: 4px solid #2a2a4a;
    border-top-color: #e94560; border-radius: 50%;
    animation: spin 1s linear infinite;
  }}
  @keyframes spin {{ to {{ transform: rotate(360deg); }} }}
  .spinner p {{ color: #8888aa; font-size: 14px; }}
</style>
</head>
<body>

<div class="header">
  <h1>Baseball Pitching - Interactive Regression</h1>
  <span class="badge">POI & Advanced Data &middot; n={n_total} pitches</span>
</div>

<div class="controls">
  <div class="control-group">
    <label>X-Axis Mode</label>
    <div class="mode-toggle">
      <button class="mode-btn active" id="xModePoi" onclick="setAxisMode('x', 'poi')">Standard</button>
      <button class="mode-btn" id="xModeAdv" onclick="setAxisMode('x', 'adv')">Advanced</button>
    </div>
  </div>
  
  <div class="control-group" id="poiXGroup">
    <label>X Axis (Standard Metric)</label>
    <select id="xSelect"></select>
  </div>

  <div class="adv-controls" id="advXGroup">
    <div class="control-group">
      <label>X Joint Metric</label>
      <select id="advXMetricSelect" style="min-width:200px;"></select>
    </div>
    <div class="control-group">
      <label>X Event</label>
      <select id="advXEventSelect" style="min-width:120px;">
        <option value="max">Maximum (+)</option>
        <option value="min">Minimum (-)</option>
        <option value="fp">Foot Plant</option>
        <option value="mer">MER</option>
        <option value="br">Ball Release</option>
        <option value="fpmer" class="fpmer-opt" style="display:none;">FP-MER (Window Max)</option>
      </select>
    </div>
  </div>

  <div class="control-group">
    <label>Y-Axis Mode</label>
    <div class="mode-toggle">
      <button class="mode-btn active" id="yModePoi" onclick="setAxisMode('y', 'poi')">Standard</button>
      <button class="mode-btn" id="yModeAdv" onclick="setAxisMode('y', 'adv')">Advanced</button>
    </div>
  </div>

  <div class="control-group" id="poiYGroup">
    <label>Y Axis (Standard Metric)</label>
    <select id="ySelect"></select>
  </div>

  <div class="adv-controls" id="advYGroup" style="display:none;">
    <div class="control-group">
      <label>Y Joint Metric</label>
      <select id="advYMetricSelect" style="min-width:200px;"></select>
    </div>
    <div class="control-group">
      <label>Y Event</label>
      <select id="advYEventSelect" style="min-width:120px;">
        <option value="max">Maximum (+)</option>
        <option value="min">Minimum (-)</option>
        <option value="fp">Foot Plant</option>
        <option value="mer">MER</option>
        <option value="br">Ball Release</option>
        <option value="fpmer" class="fpmer-opt" style="display:none;">FP-MER (Window Max)</option>
      </select>
    </div>
  </div>
  
  <button class="btn" onclick="updateChart()">Update Plot</button>
  <button class="btn btn-secondary" onclick="swapAxes()">&#8644; Swap Axes</button>
  <div class="control-group">
    <label>Filter</label>
    <div style="display:flex; gap:8px;">
      <button class="btn-filter active" id="filterAll"
              onclick="setFilter('all')">All (n={n_total})</button>
      <button class="btn-filter" id="filterShort"
              onclick="setFilter('under6')">Height &lt; 6ft (n={n_under6})</button>
    </div>
  </div>
</div>

<div class="main">
  <div class="chart-area">
    <canvas id="chart"></canvas>
  </div>
  <div class="stats-panel">
    <div class="stat-card">
      <h3>Regression Statistics</h3>
      <div class="stat-row"><span class="stat-label">R&sup2;</span>
        <span class="stat-value highlight" id="r2val">&mdash;</span></div>
      <div class="stat-row"><span class="stat-label">r (Pearson)</span>
        <span class="stat-value" id="rval">&mdash;</span></div>
      <div class="stat-row"><span class="stat-label">p-value</span>
        <span class="stat-value" id="pval">&mdash;</span></div>
      <div class="stat-row"><span class="stat-label">Slope</span>
        <span class="stat-value" id="slopeval">&mdash;</span></div>
      <div class="stat-row"><span class="stat-label">Intercept</span>
        <span class="stat-value" id="intval">&mdash;</span></div>
      <div class="stat-row"><span class="stat-label">Std Error</span>
        <span class="stat-value" id="seval">&mdash;</span></div>
      <div class="equation" id="equation">y = mx + b</div>
      <div class="n-info" id="ninfo">&mdash;</div>
    </div>
    <div class="interp">
      <h3>Interpretation</h3>
      <div class="strength-bar"><div class="strength-fill" id="strengthFill"></div></div>
      <p id="interpText">Select variables and click &ldquo;Update Plot&rdquo;.</p>
    </div>
    <div class="stat-card">
      <h3>X Variable Summary</h3>
      <div class="stat-row"><span class="stat-label">Mean</span>
        <span class="stat-value" id="xmean">&mdash;</span></div>
      <div class="stat-row"><span class="stat-label">Std Dev</span>
        <span class="stat-value" id="xstd">&mdash;</span></div>
      <div class="stat-row"><span class="stat-label">Min</span>
        <span class="stat-value" id="xmin">&mdash;</span></div>
      <div class="stat-row"><span class="stat-label">Max</span>
        <span class="stat-value" id="xmax">&mdash;</span></div>
    </div>
    <div class="stat-card">
      <h3>Y Variable Summary</h3>
      <div class="stat-row"><span class="stat-label">Mean</span>
        <span class="stat-value" id="ymean">&mdash;</span></div>
      <div class="stat-row"><span class="stat-label">Std Dev</span>
        <span class="stat-value" id="ystd">&mdash;</span></div>
      <div class="stat-row"><span class="stat-label">Min</span>
        <span class="stat-value" id="ymin">&mdash;</span></div>
      <div class="stat-row"><span class="stat-label">Max</span>
        <span class="stat-value" id="ymax">&mdash;</span></div>
    </div>
  </div>
</div>

<!-- Tooltip -->
<div id="tooltip" class="tooltip"></div>

<!-- Animation Modal -->
<div id="gifModal" class="modal">
  <div class="modal-content" style="width: 1000px; max-width: 95vw;">
    <div class="modal-header">
      <h2 id="modalTitle">Pitching Motion Analysis</h2>
      <button class="close-btn" onclick="closeModal()">&times;</button>
    </div>
    <div class="modal-body" style="flex-direction: column; align-items: stretch; gap: 10px;">
      
      <div id="loadingSpinner" class="spinner">
        <div class="spinner-ring"></div>
        <p id="loadingText">Processing 3D motion data ...</p>
      </div>

      <div id="vizArea" style="display:none; flex-direction: column; gap: 12px;">
        <!-- 3D Scene Container -->
        <div id="threeContainer" style="width:100%; height:380px; background:#000; border-radius:12px; position:relative; overflow:hidden; border: 1px solid #3a3a5a;">
          <div style="position:absolute; bottom:12px; left:12px; color:rgba(255,255,255,0.4); font-size:11px; pointer-events:none;">
            左鍵旋轉 | 右鍵平移 | 滾輪縮放
          </div>
        </div>

        <!-- Controls + TimeSeries Wrapper -->
        <div id="tsWrapper" style="position: relative;">
          <div class="ts-container" id="tsContainer" style="display:none; margin-top: 0; position: relative;">
            <h4 id="tsTitle">Time Series Data</h4>
            <canvas id="tsCanvas" style="height: 180px;"></canvas>
            <div id="tsFrameIndicator"></div>
          </div>
          <!-- Playback Controls -->
          <div id="playbackControls" style="background: #16213e; padding: 12px 20px; border-radius: 12px; display: flex; align-items: center; gap: 15px; border: 1px solid #2a2a4a;">
            <button class="btn" id="playBtn" onclick="togglePlay()" style="min-width: 80px; padding: 8px 0;">Play</button>
            <div style="flex: 1; display: flex; flex-direction: column; gap: 4px;">
              <input type="range" id="frameSlider" style="width: 100%; height: 6px; cursor: pointer;" min="0" value="0" step="1" oninput="seekFrame(this.value)">
              <div style="display: flex; justify-content: space-between; font-size: 11px; color: #888; font-family: monospace;">
                <span>START</span>
                <span id="frameText">0 / 0</span>
                <span>END</span>
              </div>
            </div>
            <div class="control-group" style="margin-bottom: 0;">
              <select id="speedSelect" style="min-width: 80px; padding: 6px; font-size: 12px;" onchange="updateSpeed()">
                <option value="0.25">0.25x</option>
                <option value="0.5">0.5x</option>
                <option value="1.0" selected>1.0x</option>
                <option value="2.0">2.0x</option>
              </select>
            </div>
            <div style="display:flex; gap:8px; border-left:1px solid #2a2a4a; padding-left:15px; margin-left:5px;">
              <button class="btn btn-secondary" id="hipAxisBtn" onclick="toggleHipAxis()" style="padding: 8px 12px; font-size: 12px;" title="延長 LASI-RASI 髖連線">髖線：關</button>
              <button class="btn btn-secondary" onclick="setView('side')" style="padding: 8px 12px; font-size: 12px;">側視角</button>
              <button class="btn btn-secondary" onclick="setView('home')" style="padding: 8px 12px; font-size: 12px;">本壘視角</button>
            </div>
          </div>
        </div>
      </div>
    </div>
  </div>
</div>

<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>

<script>
/* ── Data ──────────────────────────────────────────────── */
const DATA     = {data_json};
const COLUMNS  = {cols_json};
const DESC     = {desc_json};
const SIGN_DESC = {sign_json};
const HEIGHT   = {ht_json};
const SP       = {sp_json};
const C3D_OK   = {c3d_json};
const JA_COLS  = {ja_cols_json};
const JV_COLS  = {jv_cols_json};
const EF_COLS  = {ef_cols_json};
const FM_COLS  = {fm_cols_json};
const LK_COLS  = {lk_cols_json};
const FP_COLS  = {fp_cols_json};
const DERIVED_COLS = {derived_cols_json};
const THROWS   = {throws_json};
let currentFilter = 'all';

function getSignBase(col) {{
  if (SIGN_DESC[col]) return col;
  if (typeof ALL_ADV_BASES !== 'undefined') {{
    for (const base of ALL_ADV_BASES) {{
      if (col.startsWith(base + '_') && SIGN_DESC[base]) return base;
    }}
  }}
  return null;
}}

function withSign(col, label) {{
  const base = getSignBase(col);
  if (!base) return label;
  const sign = SIGN_DESC[base];
  if (!sign || label.includes(sign)) return label;
  return label + ' (' + sign + ')';
}}

function getPlainLabel(col) {{
  if (DESC[col]) return DESC[col];
  if (typeof ALL_ADV_BASES !== 'undefined' && ALL_ADV_BASES.includes(col)) {{
    return col.split('_').join(' ').replace(/\\b\\w/g, l => l.toUpperCase());
  }}
  const parts = col.split('_');
  const ev = parts.pop().toUpperCase();
  const base = parts.join(' ').replace(/\\b\\w/g, l => l.toUpperCase());
  const evLabel = (ev === 'MAX') ? '最大值' : (ev === 'MIN' ? '最小值' : (ev === 'FPMER' ? 'FP-MER 區間最大值' : ev));
  return base + ' (' + evLabel + ')';
}}

function getLabel(col) {{
  return withSign(col, getPlainLabel(col));
}}

let currentXMode = 'poi';
let currentYMode = 'poi';

function setAxisMode(axis, mode) {{
  if (axis === 'x') {{
    currentXMode = mode;
    document.getElementById('xModePoi').className = 'mode-btn' + (mode === 'poi' ? ' active' : '');
    document.getElementById('xModeAdv').className = 'mode-btn' + (mode === 'adv' ? ' active' : '');
    document.getElementById('poiXGroup').style.display = (mode === 'poi' ? 'block' : 'none');
    document.getElementById('advXGroup').style.display = (mode === 'adv' ? 'flex' : 'none');
  }} else {{
    currentYMode = mode;
    document.getElementById('yModePoi').className = 'mode-btn' + (mode === 'poi' ? ' active' : '');
    document.getElementById('yModeAdv').className = 'mode-btn' + (mode === 'adv' ? ' active' : '');
    document.getElementById('poiYGroup').style.display = (mode === 'poi' ? 'block' : 'none');
    document.getElementById('advYGroup').style.display = (mode === 'adv' ? 'flex' : 'none');
  }}
}}

function setFilter(mode) {{
  currentFilter = mode;
  document.getElementById('filterAll').className  = 'btn-filter' + (mode==='all'    ? ' active' : '');
  document.getElementById('filterShort').className = 'btn-filter' + (mode==='under6' ? ' active' : '');
  updateChart();
}}

function getFilteredIndices() {{
  if (currentFilter === 'all') return null;
  const idx = [];
  for (let i = 0; i < HEIGHT.length; i++)
    if (HEIGHT[i] !== null && HEIGHT[i] < 1.8288) idx.push(i);
  return idx;
}}

/* ── Dropdowns ─────────────────────────────────────────── */
const xSel = document.getElementById('xSelect');
const ySel = document.getElementById('ySelect');
const advXMetricSel = document.getElementById('advXMetricSelect');
const advXEventSel  = document.getElementById('advXEventSelect');
const advYMetricSel = document.getElementById('advYMetricSelect');
const advYEventSel  = document.getElementById('advYEventSelect');

// Populate Standard Dropdowns with Standard POIs only (not starting with bases of advanced signals)
const ALL_ADV_BASES = [...JA_COLS, ...JV_COLS, ...EF_COLS, ...FM_COLS, ...LK_COLS, ...FP_COLS, ...DERIVED_COLS];
const POI_BASE = COLUMNS.filter(c => !ALL_ADV_BASES.some(j => c.startsWith(j)));
POI_BASE.sort((a,b) => a.localeCompare(b)).forEach(col => {{
  const lbl = getPlainLabel(col);
  xSel.add(new Option(lbl, col, false, col === 'max_torso_rotational_velo'));
  ySel.add(new Option(lbl, col, false, col === 'pitch_speed_mph'));
}});

// Populate Advanced Dropdowns with Optgroups
const groups = [
  {{ label: 'Joint Angles (deg)', cols: JA_COLS }},
  {{ label: 'Joint Velocities (deg/s)', cols: JV_COLS }},
  {{ label: 'Energy Flow (Watts)', cols: EF_COLS }},
  {{ label: 'Forces & Moments (Nm/N)', cols: FM_COLS }},
  {{ label: 'Forward Kinematics (m/s)', cols: LK_COLS }},
  {{ label: 'Force Plate (N)', cols: FP_COLS }},
  {{ label: 'Derived Motion Metrics', cols: DERIVED_COLS }}
];

[advXMetricSel, advYMetricSel].forEach(sel => {{
  groups.forEach(g => {{
    if (g.cols && g.cols.length > 0) {{
      const optgroup = document.createElement('optgroup');
      optgroup.label = g.label;
      g.cols.sort((a,b) => a.localeCompare(b)).forEach(col => {{
        const lbl = getPlainLabel(col);
        optgroup.appendChild(new Option(lbl, col));
      }});
      sel.appendChild(optgroup);
    }}
  }});
  sel.addEventListener('change', () => updateEventVisibility(sel.id.includes('X') ? 'x' : 'y'));
}});

function updateEventVisibility(axis) {{
  const metricSel = (axis === 'x') ? advXMetricSel : advYMetricSel;
  const eventSel  = (axis === 'x') ? advXEventSel : advYEventSel;
  const isLinear = metricSel.value.includes('linear_velocity');
  
  const fpmerOpts = eventSel.querySelectorAll('option[value="fpmer"]');
  fpmerOpts.forEach(opt => {{
    if (isLinear) {{
      opt.style.display = 'block';
    }} else {{
      opt.style.display = 'none';
      if (eventSel.value === 'fpmer') eventSel.value = 'max';
    }}
  }});
}}
// Initial check
updateEventVisibility('x');
updateEventVisibility('y');

const METRIC_CAT = {{}};
JA_COLS.forEach(c => METRIC_CAT[c] = 'angle');
JV_COLS.forEach(c => METRIC_CAT[c] = 'velocity');
EF_COLS.forEach(c => METRIC_CAT[c] = 'energy');
FM_COLS.forEach(c => METRIC_CAT[c] = 'moment');
LK_COLS.forEach(c => METRIC_CAT[c] = 'velocity');
FP_COLS.forEach(c => METRIC_CAT[c] = 'force');
DERIVED_COLS.forEach(c => METRIC_CAT[c] = c.includes('linear_velocity') ? 'velocity' : 'distance');

function getSignalName(col) {{
  if (col === 'rear_foot_displacement_fp_br') return 'rear_foot_displacement_from_fp';
  if (col === 'hss_timing_percent') return 'torso_pelvis_angle_z';
  if (ALL_ADV_BASES.includes(col)) return col;
  for (const base of ALL_ADV_BASES) {{
    if (col.startsWith(base + '_')) return base;
  }}
  return null;
}}

function swapAxes() {{
  if (currentMode === 'adv') {{
    showToast('Cannot swap in Advanced Mode');
    return;
  }}
  const t=xSel.value; xSel.value=ySel.value; ySel.value=t; updateChart(); 
}}

/* ── Linear regression ─────────────────────────────────── */
function linreg(x,y) {{
  const n=x.length; let sx=0,sy=0,sxx=0,sxy=0,syy=0;
  for(let i=0;i<n;i++){{ sx+=x[i];sy+=y[i];sxx+=x[i]*x[i];sxy+=x[i]*y[i];syy+=y[i]*y[i]; }}
  const mx=sx/n, my=sy/n;
  const ssxx=sxx-n*mx*mx, ssxy=sxy-n*mx*my, ssyy=syy-n*my*my;
  const slope=ssxy/ssxx, intercept=my-slope*mx;
  const r=ssxy/Math.sqrt(ssxx*ssyy), r2=r*r;
  const t=r*Math.sqrt((n-2)/(1-r2));
  const se=Math.sqrt((ssyy-slope*ssxy)/(n-2))/Math.sqrt(ssxx);
  const df=n-2, p=tToP(Math.abs(t),df);
  return {{ slope,intercept,r,r2,p,se,n,mx,my,
    xstd:Math.sqrt(ssxx/(n-1)),ystd:Math.sqrt(ssyy/(n-1)),
    xmin:Math.min(...x),xmax:Math.max(...x),
    ymin:Math.min(...y),ymax:Math.max(...y) }};
}}
function tToP(t,df) {{
  const z=t*(1-1/(4*df))/Math.sqrt(1+t*t/(2*df));
  return 2*normalCDF(-Math.abs(z));
}}
function normalCDF(x) {{
  if(x>=6) return 1; if(x<=-6) return 0;
  const neg=x<0; if(neg) x=-x;
  const t=1/(1+0.2316419*x), d=0.3989422804014327;
  const p=d*Math.exp(-x*x/2)*(t*(0.319381530+t*(-0.356563782+t*(1.781477937+t*(-1.821255978+t*1.330274429)))));
  return neg?p:1-p;
}}

/* ── Canvas ────────────────────────────────────────────── */
const canvas = document.getElementById('chart');
const ctx    = canvas.getContext('2d');
const dpr    = window.devicePixelRatio || 1;

function resizeCanvas() {{
  const parent = canvas.parentElement;
  const cs = getComputedStyle(parent);
  const w = parent.clientWidth  - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight);
  const h = parent.clientHeight - parseFloat(cs.paddingTop)  - parseFloat(cs.paddingBottom);
  canvas.width  = w * dpr;
  canvas.height = h * dpr;
  canvas.style.width  = w + 'px';
  canvas.style.height = h + 'px';
  ctx.setTransform(dpr,0,0,dpr,0,0);
}}

/* ── Plotted points (for hit-testing) ──────────────────── */
let plotPoints = [];   // {{cx, cy, sp, xv, yv, hasC3d}}

function updateChart() {{
  resizeCanvas();
  const xCol = (currentXMode === 'poi') ? xSel.value : (advXMetricSel.value + '_' + advXEventSel.value);
  const yCol = (currentYMode === 'poi') ? ySel.value : (advYMetricSel.value + '_' + advYEventSel.value);
  const xAll = DATA[xCol], yAll = DATA[yCol];
  const filterIdx = getFilteredIndices();

  let x=[], y=[], sp=[];
  const loopSet = filterIdx || Array.from({{length: SP.length}}, (_,i)=>i);
  for (const i of loopSet) {{
    if (xAll[i]!==null && yAll[i]!==null) {{
      x.push(xAll[i]); y.push(yAll[i]); sp.push(SP[i]);
    }}
  }}
  if (x.length < 3) {{ ctx.clearRect(0,0,canvas.width,canvas.height); plotPoints=[]; return; }}

  const reg = linreg(x, y);

  const W = canvas.width/dpr, H = canvas.height/dpr;
  const pad = {{ top:30, right:30, bottom:60, left:70 }};
  const pw = W-pad.left-pad.right, ph = H-pad.top-pad.bottom;

  const xRange = reg.xmax-reg.xmin||1, yRange = reg.ymax-reg.ymin||1;
  const xPad = xRange*0.08, yPad = yRange*0.08;
  const x0=reg.xmin-xPad, x1=reg.xmax+xPad;
  const y0=reg.ymin-yPad, y1=reg.ymax+yPad;

  function tx(v){{ return pad.left+(v-x0)/(x1-x0)*pw; }}
  function ty(v){{ return pad.top+ph-(v-y0)/(y1-y0)*ph; }}

  ctx.clearRect(0,0,W,H);

  /* grid */
  ctx.strokeStyle='#2a2a4a'; ctx.lineWidth=0.5;
  const xTicks=niceScale(x0,x1,8), yTicks=niceScale(y0,y1,8);
  xTicks.forEach(v=>{{ ctx.beginPath();ctx.moveTo(tx(v),pad.top);ctx.lineTo(tx(v),pad.top+ph);ctx.stroke(); }});
  yTicks.forEach(v=>{{ ctx.beginPath();ctx.moveTo(pad.left,ty(v));ctx.lineTo(pad.left+pw,ty(v));ctx.stroke(); }});

  /* tick labels */
  ctx.fillStyle='#6b7280'; ctx.font='11px Segoe UI'; ctx.textAlign='center';
  xTicks.forEach(v=> ctx.fillText(formatTick(v), tx(v), pad.top+ph+20));
  ctx.textAlign='right'; ctx.textBaseline='middle';
  yTicks.forEach(v=> ctx.fillText(formatTick(v), pad.left-10, ty(v)));

  /* axis titles */
  ctx.fillStyle='#9ca3af'; ctx.font='13px Segoe UI'; ctx.textAlign='center';
  ctx.fillText(getLabel(xCol), pad.left+pw/2, H-8);
  ctx.save(); ctx.translate(16, pad.top+ph/2); ctx.rotate(-Math.PI/2);
  ctx.fillText(getLabel(yCol), 0, 0); ctx.restore();

  /* scatter points */
  plotPoints = [];
  const ptData = [];
  for (let i=0; i<x.length; i++) {{
    const cx=tx(x[i]), cy=ty(y[i]);
    const hasC3d = C3D_OK[sp[i]] || false;
    ptData.push({{ cx, cy, sp:sp[i], xv:x[i], yv:y[i], hasC3d }});
  }}
  ptData.filter(p=>!p.hasC3d).forEach(p => {{
    ctx.fillStyle='rgba(120,120,140,0.25)'; ctx.strokeStyle='rgba(120,120,140,0.5)';
    ctx.beginPath(); ctx.arc(p.cx,p.cy,3.5,0,Math.PI*2); ctx.stroke();
  }});
  ptData.filter(p=>p.hasC3d).forEach(p => {{
    const hand = THROWS[p.sp] || 'R';
    if (hand === 'L') {{
      ctx.fillStyle='rgba(233, 69, 96, 0.7)'; ctx.strokeStyle='rgba(233, 69, 96, 1.0)';
    }} else {{
      ctx.fillStyle='rgba(96,165,250,0.6)'; ctx.strokeStyle='rgba(96,165,250,0.9)';
    }}
    ctx.beginPath(); ctx.arc(p.cx,p.cy,4,0,Math.PI*2); ctx.fill(); ctx.stroke();
  }});
  plotPoints = ptData;

  /* regression line */
  const ly0=reg.slope*x0+reg.intercept, ly1=reg.slope*x1+reg.intercept;
  ctx.strokeStyle='#e94560'; ctx.lineWidth=2.5; ctx.beginPath();
  ctx.moveTo(tx(x0),ty(ly0)); ctx.lineTo(tx(x1),ty(ly1)); ctx.stroke();

  /* R2 on chart */
  ctx.fillStyle='#e94560'; ctx.font='bold 14px Segoe UI'; ctx.textAlign='left';
  ctx.fillText('R\\u00B2 = '+reg.r2.toFixed(4), pad.left+12, pad.top+22);

  /* Stats update */
  document.getElementById('r2val').textContent    = reg.r2.toFixed(4);
  const rEl = document.getElementById('rval');
  rEl.textContent = reg.r.toFixed(4);
  rEl.className   = 'stat-value ' + (reg.r>=0?'positive':'negative');
  document.getElementById('pval').textContent     = reg.p<0.0001? reg.p.toExponential(2) : reg.p.toFixed(4);
  document.getElementById('pval').className       = 'stat-value ' + (reg.p<0.05?'positive':'');
  document.getElementById('slopeval').textContent = reg.slope.toFixed(4);
  document.getElementById('intval').textContent   = reg.intercept.toFixed(4);
  document.getElementById('seval').textContent    = reg.se.toFixed(4);
  document.getElementById('equation').textContent =
    'y = '+reg.slope.toFixed(4)+'x '+(reg.intercept>=0?'+ ':'- ')+Math.abs(reg.intercept).toFixed(4);
  document.getElementById('ninfo').textContent    = 'n = '+reg.n+' valid pairs';

  document.getElementById('xmean').textContent = reg.mx.toFixed(2);
  document.getElementById('xstd').textContent  = reg.xstd.toFixed(2);
  document.getElementById('xmin').textContent  = reg.xmin.toFixed(2);
  document.getElementById('xmax').textContent  = reg.xmax.toFixed(2);
  document.getElementById('ymean').textContent = reg.my.toFixed(2);
  document.getElementById('ystd').textContent  = reg.ystd.toFixed(2);
  document.getElementById('ymin').textContent  = reg.ymin.toFixed(2);
  document.getElementById('ymax').textContent  = reg.ymax.toFixed(2);

  const absR = Math.abs(reg.r);
  let strength, color;
  if      (absR>=0.7) {{ strength='Strong';            color='#4ade80'; }}
  else if (absR>=0.4) {{ strength='Moderate';           color='#facc15'; }}
  else if (absR>=0.2) {{ strength='Weak';               color='#fb923c'; }}
  else                {{ strength='Very Weak / None';   color='#f87171'; }}
  const dir = reg.r>=0 ? 'positive' : 'negative';
  const sig = reg.p<0.05 ? 'statistically significant (p < 0.05)' : 'NOT statistically significant';
  document.getElementById('strengthFill').style.width     = (absR*100)+'%';
  document.getElementById('strengthFill').style.background = color;
  document.getElementById('interpText').innerHTML =
    '<b>'+strength+' '+dir+'</b> correlation (r = '+reg.r.toFixed(3)+').<br>'+
    'The relationship is <b>'+sig+'</b>.<br>'+
    'R\\u00B2 = '+(reg.r2*100).toFixed(1)+'% of variance explained.';
}}

/* ── Tooltip (hover) ───────────────────────────────────── */
canvas.addEventListener('mousemove', function(e){{
  const rect = canvas.getBoundingClientRect();
  const mx = e.clientX - rect.left, my = e.clientY - rect.top;
  let nearest=null, minD=Infinity;
  for(const pt of plotPoints){{
    const d=Math.hypot(pt.cx-mx, pt.cy-my);
    if(d<minD){{ minD=d; nearest=pt; }}
  }}
  const tip = document.getElementById('tooltip');
  if(nearest && minD<15){{
    const xCol = (currentXMode === 'poi') ? xSel.value : (advXMetricSel.value + '_' + advXEventSel.value);
    const yCol = (currentYMode === 'poi') ? ySel.value : (advYMetricSel.value + '_' + advYEventSel.value);
    tip.style.display='block'; tip.style.left=(e.clientX+14)+'px'; tip.style.top=(e.clientY-10)+'px';
    tip.innerHTML = '<span class="sp">'+nearest.sp+'</span><br>'+
      getLabel(xCol)+': '+nearest.xv.toFixed(2)+'<br>'+
      getLabel(yCol)+': '+nearest.yv.toFixed(2)+
      (nearest.hasC3d ? '<div class="hint">Click to view pitching animation</div>' : '');
    canvas.style.cursor = nearest.hasC3d ? 'pointer' : 'default';
  }} else {{
    tip.style.display='none'; canvas.style.cursor='default';
  }}
}});

/* ── Hit Testing & Click ───────────────────────────────── */
let currentGif = null;

canvas.addEventListener('click', function(e){{
  const rect = canvas.getBoundingClientRect();
  const mx = e.clientX-rect.left, my = e.clientY-rect.top;
  let nearest=null, minD=Infinity;
  for(const pt of plotPoints){{
    const d=Math.hypot(pt.cx-mx, pt.cy-my);
    if(d<minD){{ minD=d; nearest=pt; }}
  }}
  if(nearest && minD<20){{
    if(nearest.hasC3d) openAnimation(nearest.sp, nearest.xv, nearest.yv);
    else showToast('No C3D file for ' + nearest.sp);
  }}
}});

/* ── Motion Viewer (Three.js) ────────────────────────── */
let threeScene, threeCamera, threeRenderer, threeControls;
let skeletonGroup;
let poolLines = [], poolJoints = {{}};
let hipAxisLine = null;
let showHipAxis = false;
let motionData = null;
let isPlaying = false;
let currentFrame = 0;
let lastFrameTime = 0;
let playbackSpeed = 1.0;

function initThree() {{
  const container = document.getElementById('threeContainer');
  if (threeRenderer) return;

  threeScene = new THREE.Scene();
  threeScene.background = new THREE.Color(0x0a0a12);
  
  threeCamera = new THREE.PerspectiveCamera(40, container.clientWidth / (container.clientHeight || 1), 1, 100000);
  threeCamera.position.set(0, 1000, 5000); // Side view (Z-offset)

  threeRenderer = new THREE.WebGLRenderer({{ antialias: true }});
  threeRenderer.setPixelRatio(window.devicePixelRatio);
  threeRenderer.setSize(container.clientWidth || 800, container.clientHeight || 500);
  container.appendChild(threeRenderer.domElement);

  threeControls = new THREE.OrbitControls(threeCamera, threeRenderer.domElement);
  threeControls.enableDamping = true;
  threeControls.enableRotate = false; // Locked as requested
  threeControls.enablePan = false;    // Locked as requested

  const axesHelper = new THREE.AxesHelper(500);
  threeScene.add(axesHelper);

  const grid = new THREE.GridHelper(5000, 20, 0x2a2a4a, 0x1a1a2e);
  threeScene.add(grid);

  const ambient = new THREE.AmbientLight(0xffffff, 1.0);
  threeScene.add(ambient);

  skeletonGroup = new THREE.Group();
  threeScene.add(skeletonGroup);

  animateThree();
}}

function resizeThree() {{
  const container = document.getElementById('threeContainer');
  if (!threeRenderer || !container.clientWidth) return;
  threeCamera.aspect = container.clientWidth / container.clientHeight;
  threeCamera.updateProjectionMatrix();
  threeRenderer.setSize(container.clientWidth, container.clientHeight);
}}

function animateThree(time) {{
  requestAnimationFrame(animateThree);
  
  if (isPlaying && motionData) {{
    const now = performance.now();
    const delta = (now - lastFrameTime) / 1000;
    const fps = motionData.metadata.fps || 120;
    const frameTime = 1 / (fps * playbackSpeed || 1);
    
    if (delta >= frameTime) {{
      currentFrame = (currentFrame + 1) % motionData.metadata.n_frames;
      updateFrame(currentFrame);
      lastFrameTime = now;
    }}
  }}

  if (threeControls) threeControls.update();
  if (threeRenderer) threeRenderer.render(threeScene, threeCamera);
}}

function updateFrame(f) {{
  if (!motionData || !motionData.frames[f]) return;
  const frame = motionData.frames[f];
  const conn = motionData.metadata.connections;

  poolLines.forEach(item => {{
    const {{ line, m1, m2 }} = item;
    if (frame[m1] && frame[m2]) {{
      const pos = line.geometry.attributes.position;
      pos.array[0] = frame[m1][0]; pos.array[1] = frame[m1][1]; pos.array[2] = frame[m1][2];
      pos.array[3] = frame[m2][0]; pos.array[4] = frame[m2][1]; pos.array[5] = frame[m2][2];
      pos.needsUpdate = true;
      line.visible = true;
    }} else {{
      line.visible = false;
    }}
  }});

  if (hipAxisLine && showHipAxis && frame.LASI && frame.RASI) {{
    const lx = frame.LASI[0], ly = frame.LASI[1], lz = frame.LASI[2];
    const rx = frame.RASI[0], ry = frame.RASI[1], rz = frame.RASI[2];
    const mx = (lx + rx) / 2, my = (ly + ry) / 2, mz = (lz + rz) / 2;
    const dx = rx - lx, dy = ry - ly, dz = rz - lz;
    const pos = hipAxisLine.geometry.attributes.position;
    // Three times the LASI-RASI width, centered on the pelvis.
    pos.array[0] = mx - 1.5 * dx; pos.array[1] = my - 1.5 * dy; pos.array[2] = mz - 1.5 * dz;
    pos.array[3] = mx + 1.5 * dx; pos.array[4] = my + 1.5 * dy; pos.array[5] = mz + 1.5 * dz;
    pos.needsUpdate = true;
    hipAxisLine.visible = true;
  }} else if (hipAxisLine) {{
    hipAxisLine.visible = false;
  }}

  Object.keys(poolJoints).forEach(m => {{
    const joint = poolJoints[m];
    if (frame[m]) {{
      joint.position.set(...frame[m]);
      joint.visible = true;
    }} else {{
      joint.visible = false;
    }}
  }});

  document.getElementById('frameSlider').value = f;
  document.getElementById('frameText').textContent = f + ' / ' + (motionData.metadata.n_frames - 1);
  var _tsInd = document.getElementById('tsFrameIndicator');
  if (_tsInd && window._tsLayout && motionData && motionData.metadata.times) {{
    var t = motionData.metadata.times[f];
    var _prog = (t - window._tsLayout.minT) / (window._tsLayout.maxT - window._tsLayout.minT || 1);
    
    if (_prog >= 0 && _prog <= 1) {{
      _tsInd.style.display = 'block';
      _tsInd.style.left = (12 + window._tsLayout.padL + _prog * window._tsLayout.pw) + 'px';
    }} else {{
      _tsInd.style.display = 'none';
    }}
  }}
}}

function createObjectPools() {{
  if (!motionData) return;
  const conn = motionData.metadata.connections;
  const allMarkers = Object.keys(motionData.frames[0] || {{}});
  
  skeletonGroup.clear();
  poolLines = [];
  poolJoints = {{}};
  hipAxisLine = null;

  const lineMat = new THREE.LineBasicMaterial({{ color: 0x60a5fa, transparent: true, opacity: 0.8 }});
  conn.forEach(([m1, m2]) => {{
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(6), 3));
    const line = new THREE.Line(geo, lineMat);
    line.visible = false;
    skeletonGroup.add(line);
    poolLines.push({{ line, m1, m2 }});
  }});

  const hipAxisGeo = new THREE.BufferGeometry();
  hipAxisGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(6), 3));
  const hipAxisMat = new THREE.LineBasicMaterial({{ color: 0xff0000 }});
  hipAxisLine = new THREE.Line(hipAxisGeo, hipAxisMat);
  hipAxisLine.visible = false;
  hipAxisLine.renderOrder = 1;
  skeletonGroup.add(hipAxisLine);

  const jointGeo = new THREE.SphereGeometry(15, 8, 8);
  const jointMat = new THREE.MeshBasicMaterial({{ color: 0xe94560 }});
  allMarkers.forEach(m => {{
    const joint = new THREE.Mesh(jointGeo, jointMat);
    joint.visible = false;
    skeletonGroup.add(joint);
    poolJoints[m] = joint;
  }});
}}

function toggleHipAxis() {{
  showHipAxis = !showHipAxis;
  const btn = document.getElementById('hipAxisBtn');
  btn.textContent = showHipAxis ? '髖線：開' : '髖線：關';
  btn.classList.toggle('active', showHipAxis);
  updateFrame(currentFrame);
}}

function togglePlay() {{
  isPlaying = !isPlaying;
  document.getElementById('playBtn').textContent = isPlaying ? 'Pause' : 'Play';
  lastFrameTime = performance.now();
}}

function seekFrame(f) {{
  currentFrame = parseInt(f);
  isPlaying = false;
  document.getElementById('playBtn').textContent = 'Play';
  updateFrame(currentFrame);
}}

function updateSpeed() {{
  playbackSpeed = parseFloat(document.getElementById('speedSelect').value);
}}

let lastOpenSp = null;
function setView(type) {{
  if (!motionData || !threeControls) return;
  
  // Calculate average position to center target
  const frame0 = motionData.frames[0];
  const avg = [0, 0, 0];
  let count = 0;
  Object.values(frame0).forEach(p => {{ avg[0]+=p[0]; avg[1]+=p[1]; avg[2]+=p[2]; count++; }});
  if (count === 0) return;
  const target = new THREE.Vector3(avg[0]/count, avg[1]/count, avg[2]/count);
  
  threeControls.target.copy(target);
  
  if (type === 'home') {{
    // Standard view from Home Plate (looking back at pitcher)
    threeCamera.position.set(target.x + 8000, target.y + 1000, target.z);
  }} else if (type === 'side') {{
    // Side view: show Open Side (Chest side)
    const hand = THROWS[lastOpenSp] || 'R';
    const lateral_offset = (hand === 'R') ? 5000 : -5000; 
    threeCamera.position.set(target.x, target.y + 1000, target.z + lateral_offset);
  }}
  
  threeControls.update();
  threeCamera.lookAt(target);
}}

function openAnimation(sp, xVal, yVal) {{
  lastOpenSp = sp;
  const modal = document.getElementById('gifModal');
  modal.style.display = 'flex';
  
  const _xCol = (currentXMode === 'poi') ? xSel.value : (advXMetricSel.value + '_' + advXEventSel.value);
  const _yCol = (currentYMode === 'poi') ? ySel.value : (advYMetricSel.value + '_' + advYEventSel.value);
  
  let titleStr = '投球動作分析 - ' + sp;
  if (xVal !== undefined && yVal !== undefined) {{
    titleStr += ' | ' + getLabel(_xCol) + ': ' + xVal.toFixed(2) + ' | ' + getLabel(_yCol) + ': ' + yVal.toFixed(2);
  }}
  document.getElementById('modalTitle').textContent = titleStr;
  document.getElementById('loadingSpinner').style.display = 'flex';
  document.getElementById('vizArea').style.display = 'none';
  document.getElementById('tsContainer').style.display = 'none';
  document.getElementById('tsWrapper').classList.remove('overlay-mode');
  window._tsLayout = null;
  var tsInd = document.getElementById('tsFrameIndicator'); if(tsInd) tsInd.style.display = 'none';
  
  initThree();

  const sigX = getSignalName(_xCol);
  const sigY = getSignalName(_yCol);

  const fetches = [fetch('/api/motion_data?sp=' + sp).then(r => r.json())];
  if (sigX) fetches.push(fetch('/api/timeseries?sp=' + sp + '&metric=' + sigX).then(r => r.json()));
  else fetches.push(Promise.resolve(null));
  
  if (sigY && sigY !== sigX) fetches.push(fetch('/api/timeseries?sp=' + sp + '&metric=' + sigY).then(r => r.json()));
  else fetches.push(Promise.resolve(null));

  Promise.all(fetches).then(([mdata, tdataX, tdataY]) => {{
    if (mdata.error) {{
      document.getElementById('loadingText').textContent = '錯誤: ' + mdata.error;
      return;
    }}
    
    motionData = mdata;
    createObjectPools();

    const slider = document.getElementById('frameSlider');
    slider.max = motionData.metadata.n_frames - 1;
    slider.value = 0;
    currentFrame = 0;
    isPlaying = true;
    document.getElementById('playBtn').textContent = 'Pause';
    
    document.getElementById('loadingSpinner').style.display = 'none';
    document.getElementById('vizArea').style.display = 'flex';
    
    setTimeout(resizeThree, 50);
    
    // Auto center
    const frame0 = motionData.frames[0];
    const avg = [0, 0, 0]; let count = 0;
    Object.values(frame0).forEach(p => {{ avg[0]+=p[0]; avg[1]+=p[1]; avg[2]+=p[2]; count++; }});
    if(count > 0) {{
      setView('side');
    }}
    updateFrame(0);

    if ((tdataX && !tdataX.error) || (tdataY && !tdataY.error)) {{
      drawTimeSeries(tdataX, sigX, tdataY, sigY, (currentXMode === 'adv' ? advXEventSel.value : null), _xCol, _yCol);
      document.getElementById('tsWrapper').classList.add('overlay-mode');
    }} else {{
      document.getElementById('tsContainer').style.display = 'none';
      document.getElementById('tsWrapper').classList.remove('overlay-mode');
    }}
  }}).catch(err => {{
    console.error(err);
    document.getElementById('loadingText').textContent = '載入過程發生錯誤';
  }});
}}

function drawTimeSeries(data1, name1, data2, name2, highlightEvent, orig1, orig2) {{
  const container = document.getElementById('tsContainer');
  container.style.display = 'block';
  
  let labelParts = [];
  if (data1 && !data1.error) labelParts.push(getLabel(name1));
  if (data2 && !data2.error) labelParts.push(getLabel(name2));
  document.getElementById('tsTitle').textContent = '完整時序數據: ' + labelParts.join(' vs ');

  const canvas = document.getElementById('tsCanvas');
  const dpr = window.devicePixelRatio || 1;
  
  setTimeout(() => {{
      const rect = canvas.getBoundingClientRect();
      const W = rect.width || canvas.clientWidth || 600;
      const H = rect.height || canvas.clientHeight || 160;
      canvas.width = W * dpr; canvas.height = H * dpr;
      const ctx = canvas.getContext('2d');
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      
      const has1 = data1 && !data1.error;
      const has2 = data2 && !data2.error;
      if (!has1 && !has2) return;

      const t1 = has1 ? data1.time : [];
      const v1 = has1 ? data1.value : [];
      const t2 = has2 ? data2.time : [];
      const v2 = has2 ? data2.value : [];
      
      const allT = [...t1, ...t2];
      const minT = Math.min(...allT), maxT = Math.max(...allT);
      
      const sameUnit = (has1 && has2) ? (METRIC_CAT[name1] === METRIC_CAT[name2]) : true;
      
      const pad = {{t:15, r:45, b:25, l:45}};
      const pw = W-pad.l-pad.r, ph = H-pad.t-pad.b;
      window._tsLayout = {{padL: pad.l, pw: pw, minT: minT, maxT: maxT}};
      
      const tx = val => pad.l + (val-minT)/(maxT-minT||1)*pw;
      
      ctx.clearRect(0,0,W,H);
      
      // Draw Grid / Axis 1 (Blue)
      if (has1) {{
        let minV1 = Math.min(...v1), maxV1 = Math.max(...v1);
        let minV2 = has2 ? Math.min(...v2) : minV1;
        let maxV2 = has2 ? Math.max(...v2) : maxV1;

        // Align Zeros if different units and both cross zero
        if (!sameUnit && has1 && has2 && minV1 < 0 && maxV1 > 0 && minV2 < 0 && maxV2 > 0) {{
          const r1 = maxV1 / -minV1, r2 = maxV2 / -minV2;
          if (r1 > r2) maxV2 = -minV2 * r1; else maxV1 = -minV1 * r2;
        }}

        const plotMin = sameUnit ? Math.min(minV1, minV2) : minV1;
        const plotMax = sameUnit ? Math.max(maxV1, maxV2) : maxV1;
        const ty1 = val => pad.t + ph - (val-plotMin)/(plotMax-plotMin||1)*ph;
        
        ctx.strokeStyle='#3a3a5a'; ctx.lineWidth=1;
        // Horizontal grid lines
        [0.25, 0.5, 0.75].forEach(pct => {{
          const y = pad.t + ph * (1 - pct);
          ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(pad.l+pw, y); ctx.stroke();
        }});
        
        // Zero Line (Unified)
        if (plotMin <= 0 && plotMax >= 0) {{
          ctx.strokeStyle='rgba(255,255,255,0.6)'; ctx.lineWidth=1.5; ctx.setLineDash([5,5]);
          ctx.beginPath(); ctx.moveTo(pad.l, ty1(0)); ctx.lineTo(pad.l+pw, ty1(0)); ctx.stroke();
          ctx.setLineDash([]);
        }}
        
        ctx.fillStyle='#60a5fa'; ctx.font='10px Arial'; ctx.textAlign='right';
        ctx.fillText(plotMin.toFixed(1), pad.l-5, ty1(plotMin)+3);
        ctx.fillText(plotMax.toFixed(1), pad.l-5, ty1(plotMax)+3);
        
        ctx.strokeStyle='#60a5fa'; ctx.lineWidth=2; ctx.beginPath();
        for(let i=0; i<t1.length; i++) {{
          if(i===0) ctx.moveTo(tx(t1[i]), ty1(v1[i])); else ctx.lineTo(tx(t1[i]), ty1(v1[i]));
        }}
        ctx.stroke();
      }}
      
      // Draw Axis 2 (Yellow)
      if (has2) {{
        let minV2_orig = Math.min(...v2), maxV2_orig = Math.max(...v2);
        let minV2 = minV2_orig, maxV2 = maxV2_orig;
        let minV1 = has1 ? Math.min(...v1) : minV2;
        let maxV1 = has1 ? Math.max(...v1) : maxV2;

        // Align Zeros (must match Axis 1 logic)
        if (!sameUnit && has1 && has2 && minV1 < 0 && maxV1 > 0 && minV2 < 0 && maxV2 > 0) {{
          const r1 = maxV1 / -minV1, r2 = maxV2 / -minV2;
          if (r1 > r2) maxV2 = -minV2 * r1; else maxV1 = -minV1 * r2;
        }}

        const plotMin = sameUnit ? Math.min(minV1, minV2) : minV2;
        const plotMax = sameUnit ? Math.max(maxV1, maxV2) : maxV2;
        const ty2 = val => pad.t + ph - (val-plotMin)/(plotMax-plotMin||1)*ph;
          
        if (!sameUnit) {{
          ctx.fillStyle='#facc15'; ctx.font='10px Arial'; ctx.textAlign='left';
          ctx.fillText(minV2_orig.toFixed(1), pad.l+pw+5, ty2(minV2_orig)+3);
          ctx.fillText(maxV2_orig.toFixed(1), pad.l+pw+5, ty2(maxV2_orig)+3);
        }}
        
        // Zero Line for axis 2 removed (unified with axis 1)
        
        ctx.strokeStyle='#facc15'; ctx.lineWidth=2; ctx.beginPath();
        for(let i=0; i<t2.length; i++) {{
          if(i===0) ctx.moveTo(tx(t2[i]), ty2(v2[i])); else ctx.lineTo(tx(t2[i]), ty2(v2[i]));
        }}
        ctx.stroke();
      }}

      // Events
      const events = (data1 && data1.events) || (data2 && data2.events);
      if (events) {{
        const colors = {{fp:'#4ade80', mer:'#facc15', br:'#e94560'}};
        const eventLabels = {{fp:'FP', mer:'MER', br:'BR'}};
        Object.keys(events).forEach(k => {{
          const evT = events[k]; if(!evT || evT < minT || evT > maxT) return;
          const x = tx(evT);
          ctx.strokeStyle = colors[k]; ctx.setLineDash([4,2]); ctx.beginPath();
          ctx.moveTo(x, pad.t); ctx.lineTo(x, pad.t+ph); ctx.stroke();
          ctx.fillStyle = colors[k]; ctx.textAlign='center'; ctx.font='10px Arial';
          ctx.fillText(eventLabels[k], x, H-5);
          
          if(k === highlightEvent && has1) {{
              const nearestIdx = t1.findIndex(time=>Math.abs(time-evT)<0.005);
              if(nearestIdx !== -1) {{
                  const minV1 = Math.min(...v1), maxV1 = Math.max(...v1);
                  const ty1 = val => pad.t + ph - (val-minV1)/(maxV1-minV1||1)*ph;
                  ctx.beginPath(); ctx.arc(x, ty1(v1[nearestIdx]), 5,0,Math.PI*2); ctx.fill();
                  ctx.strokeStyle='#fff'; ctx.lineWidth=1; ctx.setLineDash([]); ctx.stroke();
              }}
          }}
        }});
        
        [[data1, orig1], [data2, orig2]].forEach(pair => {{
            const data = pair[0], orig = pair[1];
            if (orig === 'hss_timing_percent' && data && !data.error && events.fp && events.br) {{
                let peakTime = null, peakVal = -Infinity;
                for(let i=0; i<data.time.length; i++) {{
                    const t = data.time[i];
                    if (t >= events.fp - 0.1 && t <= events.br) {{
                        if (data.value[i] > peakVal) {{
                            peakVal = data.value[i];
                            peakTime = t;
                        }}
                    }}
                }}
                if (peakTime !== null) {{
                    const x = tx(peakTime);
                    ctx.strokeStyle = '#a855f7'; ctx.setLineDash([4,2]); ctx.beginPath();
                    ctx.moveTo(x, pad.t); ctx.lineTo(x, pad.t+ph); ctx.stroke();
                    ctx.fillStyle = '#a855f7'; ctx.textAlign='center'; ctx.font='10px Arial';
                    ctx.fillText('HSS PEAK', x, pad.t - 4);
                }}
            }}
        }});
      }}
  }}, 50);
}}

function closeModal() {{
  document.getElementById('gifModal').style.display = 'none';
  isPlaying = false;
}}
document.getElementById('gifModal').addEventListener('click', function(e){{ if (e.target === this) closeModal(); }});
document.addEventListener('keydown', function(e){{ if (e.key === 'Escape') closeModal(); }});

function formatTick(v) {{ return Math.abs(v)>=1000 ? v.toFixed(0) : (Math.abs(v)>=1 ? v.toFixed(1) : v.toFixed(3)); }}
function niceScale(lo,hi,t) {{
  const range=hi-lo, rough=range/t, mag=Math.pow(10,Math.floor(Math.log10(rough||1))), res=rough/mag;
  let nice = res<=1.5?1:(res<=3?2:(res<=7?5:10));
  const step=nice*mag, start=Math.ceil(lo/step)*step, ticks=[];
  for(let v=start;v<=hi;v+=step) ticks.push(v); return ticks;
}}
function showToast(msg) {{
  let t = document.getElementById('toastMsg');
  if(!t){{ t=document.createElement('div'); t.id='toastMsg'; t.style.cssText='position:fixed;bottom:40px;left:50%;transform:translateX(-50%);background:#2a2a4a;color:#f87171;border:1px solid #f87171;padding:12px 24px;border-radius:10px;z-index:600;transition:opacity .3s;'; document.body.appendChild(t); }}
  t.textContent=msg; t.style.opacity='1'; setTimeout(()=>t.style.opacity='0',2000);
}}

function recalcLayout() {{
  const hdr=document.querySelector('.header'), ctrl=document.querySelector('.controls'), main=document.querySelector('.main');
  main.style.height = (window.innerHeight - hdr.offsetHeight - ctrl.offsetHeight - 32) + 'px';
  updateChart();
}}
window.addEventListener('resize', recalcLayout);
recalcLayout();
</script>
</body>
</html>"""


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────
def main():
    ROOT = Path(__file__).resolve().parents[2]
    os.chdir(ROOT)
    print("Working directory:", ROOT)

    # ── Load data ──────────────────────────────────────
    print("Loading POI data ...")
    poi  = pd.read_csv('data/poi/poi_metrics.csv')
    meta = pd.read_csv('data/metadata.csv')
    poi  = poi.merge(meta[['session_pitch', 'session_height_m', 'session_mass_kg']],
                     on='session_pitch', how='left')
    # Convert to user-friendly units
    poi['height_cm'] = (poi['session_height_m'] * 100).round(2)
    poi['weight_kg'] = poi['session_mass_kg'].round(2)

    # --- Applied Global Filter (Remove non-physical outliers) ---
    initial_count = len(poi)
    # Energy transfer > 700 J is considered a sensor/calculation artifact
    poi = poi[(poi['shoulder_transfer_fp_br'] < 700) & (poi['shoulder_transfer_fp_br'] > 0)]
    print(f"  Global Filter: Removed {initial_count - len(poi)} pitches with non-physical energy values (>700J).")

    # Calculate normalized elbow varus moment
    if 'elbow_varus_moment' in poi.columns:
        # Formula 1: Nm / (mass_kg * 9.81 * height_m) * 100
        poi['elbow_varus_moment_normalized'] = (poi['elbow_varus_moment'] / (poi['session_mass_kg'] * 9.81 * poi['session_height_m'])) * 100
        # Formula 2: Nm / mass_kg
        poi['elbow_varus_moment_norm_bw'] = poi['elbow_varus_moment'] / poi['session_mass_kg']

    # ── Build session_pitch -> c3d file path mapping ───
    c3d_map = {}
    for _, row in meta.iterrows():
        sp   = str(row['session_pitch'])
        uid  = f"{int(row['user']):06d}"
        fp   = ROOT / 'data' / 'c3d' / uid / str(row['filename_new'])
        if fp.exists():
            c3d_map[sp] = str(fp)
    print(f"C3D files available: {len(c3d_map)} / {len(meta)}")

    # ── Event time map ─────────────────────────────────
    if 'fp_poi_time' not in poi.columns:
        raise RuntimeError("poi_metrics.csv must include fp_poi_time before running interactive_regression.py")
    fp_poi_map = {
        str(r['session_pitch']): float(r['fp_poi_time'])
        for _, r in poi[['session_pitch', 'fp_poi_time']].dropna().iterrows()
    }
    _CFG['visual_fp_map'] = fp_poi_map
    print(f"  FP POI time defined for {len(fp_poi_map)} pitches.")
    print("Loading advanced metrics (angles, velos, energy) ...")
    
    event_cols = ['session_pitch', 'time', 'pkh_time', 'fp_10_time', 'fp_100_time', 'MER_time', 'BR_time', 'MIR_time', 'fp_poi_time']
    event_map = {'fp': 'fp_poi_time', 'mer': 'MER_time', 'br': 'BR_time'}

    def aggregate_time_series(df, base_cols, df_name):
        print(f"  Aggregating {df_name} (using fp_poi_time) ...")
        def aggregate_pitch(group):
            res = {}
            sp = str(group.name)
            for col in base_cols:
                res[f"{col}_max"] = group[col].max()
                res[f"{col}_min"] = group[col].min()
            
            times = group['time'].values
            for key, ev_col in event_map.items():
                ev_time = np.nan
                # Override 'fp' with Absolute FP if available
                if key == 'fp' and sp in _CFG.get('visual_fp_map', {}):
                    ev_time = _CFG['visual_fp_map'][sp]
                elif ev_col in group.columns:
                    ev_time = group[ev_col].iloc[0]
                
                if pd.isna(ev_time):
                    for col in base_cols: res[f"{col}_{key}"] = np.nan
                else:
                    idx = np.argmin(np.abs(times - ev_time))
                    for col in base_cols:
                        res[f"{col}_{key}"] = group[col].iloc[idx]
            
            # --- New FP-MER Window Max Logic ---
            fp_time = _CFG.get('visual_fp_map', {}).get(sp)
            if fp_time is None and 'fp_100_time' in group.columns:
                fp_time = group['fp_100_time'].iloc[0]
            mer_time = group['MER_time'].iloc[0] if 'MER_time' in group.columns else np.nan
            
            if not pd.isna(fp_time) and not pd.isna(mer_time):
                # Only calculate for linear velocity columns to save time/space
                window = group[(group['time'] >= fp_time) & (group['time'] <= mer_time)]
                for col in base_cols:
                    if 'linear_velocity' in col:
                        res[f"{col}_fpmer"] = window[col].max() if not window.empty else np.nan
            else:
                for col in base_cols:
                    if 'linear_velocity' in col: res[f"{col}_fpmer"] = np.nan

            return pd.Series(res)
        return df.groupby('session_pitch').apply(aggregate_pitch, include_groups=False).reset_index()

    cache_dir = ROOT / '.interactive_cache'
    cache_dir.mkdir(exist_ok=True)

    def aggregate_time_series_cached(df, base_cols, df_name, source_paths, cache_key):
        cache_path = cache_dir / f'{cache_key}.pkl'
        sig = _cache_signature(
            ROOT,
            {
                'poi_metrics': ROOT / 'data' / 'poi' / 'poi_metrics.csv',
                **{name: path for name, path in source_paths.items()},
            },
        )
        if cache_path.exists():
            try:
                cached = pd.read_pickle(cache_path)
                if cached.get('signature') == sig:
                    print(f"  Loading cached {df_name} aggregate ...")
                    return cached['data']
                print(f"  Cache stale for {df_name}; rebuilding ...")
            except Exception as exc:
                print(f"  Cache unreadable for {df_name}; rebuilding ({exc}) ...")
        agg = aggregate_time_series(df, base_cols, df_name)
        pd.to_pickle({'signature': sig, 'data': agg}, cache_path)
        return agg

    def read_csv_cached(path, df_name):
        cache_path = cache_dir / f"{Path(path).stem}_raw.pkl"
        sig = _cache_signature(ROOT, {Path(path).stem: path})
        if cache_path.exists():
            try:
                cached = pd.read_pickle(cache_path)
                if cached.get('signature') == sig:
                    print(f"  Loading cached {df_name} raw data ...")
                    return cached['data']
                print(f"  Raw cache stale for {df_name}; reading CSV ...")
            except Exception as exc:
                print(f"  Raw cache unreadable for {df_name}; reading CSV ({exc}) ...")
        df = pd.read_csv(path)
        pd.to_pickle({'signature': sig, 'data': df}, cache_path)
        return df

    def get_cached_dataframe(cache_key, df_name, source_paths, builder):
        cache_path = cache_dir / f'{cache_key}.pkl'
        sig = _cache_signature(
            ROOT,
            {
                'poi_metrics': ROOT / 'data' / 'poi' / 'poi_metrics.csv',
                **{name: path for name, path in source_paths.items()},
            },
        )
        if cache_path.exists():
            try:
                cached = pd.read_pickle(cache_path)
                if cached.get('signature') == sig:
                    print(f"  Loading cached {df_name} ...")
                    return cached['data']
                print(f"  Cache stale for {df_name}; rebuilding ...")
            except Exception as exc:
                print(f"  Cache unreadable for {df_name}; rebuilding ({exc}) ...")
        data = builder()
        pd.to_pickle({'signature': sig, 'data': data}, cache_path)
        return data

    # Joint Angles
    ja_path = ROOT / 'data' / 'full_sig' / 'joint_angles.csv'
    if ja_path.exists():
        ja = read_csv_cached(ja_path, "joint angles")
        ja_base_cols = [c for c in ja.columns if c not in event_cols]
        _CFG['ja_data'] = ja
        _CFG['ja_cols'] = ja_base_cols
        ja_agg = aggregate_time_series_cached(ja, ja_base_cols, "joint angles", {'joint_angles': ja_path}, 'joint_angles_agg')
        # Ensure we don't have duplicate columns before merging
        overlap = [c for c in ja_agg.columns if c in poi.columns and c != 'session_pitch']
        if overlap: poi = poi.drop(columns=overlap)
        poi = poi.merge(ja_agg, on='session_pitch', how='left')
    else:
        print("Warning: joint_angles.csv not found.")

    # Joint Velocities
    jv_path = ROOT / 'data' / 'full_sig' / 'joint_velos.csv'
    if jv_path.exists():
        jv = read_csv_cached(jv_path, "joint velocities")
        if 'torso_velo_x' in jv.columns:
            # Note: torso_velo_x sign is inconsistent with torso_angle_x change direction in raw data.
            # Negating it here to ensure consistency (v = dA/dt).
            jv['torso_velo_x'] = -jv['torso_velo_x']
        jv_base_cols = [c for c in jv.columns if c not in event_cols]
        _CFG['jv_data'] = jv
        _CFG['jv_cols'] = jv_base_cols
        jv_agg = aggregate_time_series_cached(jv, jv_base_cols, "joint velocities", {'joint_velos': jv_path}, 'joint_velos_agg')
        overlap = [c for c in jv_agg.columns if c in poi.columns and c != 'session_pitch']
        if overlap: poi = poi.drop(columns=overlap)
        poi = poi.merge(jv_agg, on='session_pitch', how='left')
    else:
        print("Warning: joint_velos.csv not found.")

    # Energy Flow
    ef_path = ROOT / 'data' / 'full_sig' / 'energy_flow.csv'
    if ef_path.exists():
        ef = read_csv_cached(ef_path, "energy flow")
        ef_base_cols = [c for c in ef.columns if c not in event_cols]
        _CFG['ef_data'] = ef
        _CFG['ef_cols'] = ef_base_cols
        ef_agg = aggregate_time_series_cached(ef, ef_base_cols, "energy flow", {'energy_flow': ef_path}, 'energy_flow_agg')
        overlap = [c for c in ef_agg.columns if c in poi.columns and c != 'session_pitch']
        if overlap: poi = poi.drop(columns=overlap)
        poi = poi.merge(ef_agg, on='session_pitch', how='left')
    else:
        print("Warning: energy_flow.csv not found.")

    # Forces & Moments
    fm_path = ROOT / 'data' / 'full_sig' / 'forces_moments.csv'
    if fm_path.exists():
        fm = read_csv_cached(fm_path, "forces & moments")
        fm_base_cols = [c for c in fm.columns if c not in event_cols]
        _CFG['fm_data'] = fm
        _CFG['fm_cols'] = fm_base_cols
        fm_agg = aggregate_time_series_cached(fm, fm_base_cols, "forces & moments", {'forces_moments': fm_path}, 'forces_moments_agg')
        overlap = [c for c in fm_agg.columns if c in poi.columns and c != 'session_pitch']
        if overlap: poi = poi.drop(columns=overlap)
        poi = poi.merge(fm_agg, on='session_pitch', how='left')
    else:
        print("Warning: forces_moments.csv not found.")

    # Forward Kinematics (X-component)
    lk_path = ROOT / 'data' / 'full_sig' / 'linear_kinematics.csv'
    if lk_path.exists():
        lk = read_csv_cached(lk_path, "forward kinematics")
        lk_base_cols = [c for c in lk.columns if c not in event_cols]
        _CFG['lk_data'] = lk
        _CFG['lk_cols'] = lk_base_cols
        lk_agg = aggregate_time_series_cached(lk, lk_base_cols, "forward kinematics", {'linear_kinematics': lk_path}, 'linear_kinematics_agg')
        overlap = [c for c in lk_agg.columns if c in poi.columns and c != 'session_pitch']
        if overlap: poi = poi.drop(columns=overlap)
        poi = poi.merge(lk_agg, on='session_pitch', how='left')
    else:
        print("Warning: linear_kinematics.csv not found.")

    # Ground Reaction Forces
    fp_path = ROOT / 'data' / 'full_sig' / 'force_plate.csv'
    if fp_path.exists():
        fp_df = read_csv_cached(fp_path, "force plate")
        # Calculate derived metrics
        fp_df['lead_grf_mag'] = np.sqrt(fp_df['lead_force_x']**2 + fp_df['lead_force_y']**2 + fp_df['lead_force_z']**2)
        
        fp_base_cols = [c for c in fp_df.columns if c not in event_cols]
        _CFG['fp_data'] = fp_df
        _CFG['fp_cols'] = fp_base_cols
        fp_agg = aggregate_time_series_cached(fp_df, fp_base_cols, "force plate", {'force_plate': fp_path}, 'force_plate_agg')
        overlap = [c for c in fp_agg.columns if c in poi.columns and c != 'session_pitch']
        if overlap: poi = poi.drop(columns=overlap)
        poi = poi.merge(fp_agg, on='session_pitch', how='left')
    else:
        print("Warning: force_plate.csv not found.")

    # Landmark-derived motion metrics
    lm_path = ROOT / 'data' / 'full_sig' / 'landmarks.csv'
    rear_foot_cols = ['rear_ankle_jc_x', 'rear_ankle_jc_y', 'rear_ankle_jc_z']
    if lm_path.exists():
        lm = read_csv_cached(lm_path, "landmarks")
        derived_cols = []
        if 'centerofmass_x' in lm.columns:
            derived_cols.append('centerofmass_linear_velocity')
        else:
            print("Warning: centerofmass_x not found in landmarks.csv.")
        if all(c in lm.columns for c in rear_foot_cols):
            derived_cols.append('rear_foot_displacement_from_fp')
        else:
            print("Warning: rear ankle landmark columns not found in landmarks.csv.")

        if derived_cols:
            def add_rear_foot_displacement(group):
                group = group.sort_values('time').copy()
                sp = str(group['session_pitch'].iloc[0])
                fp_time = _CFG.get('visual_fp_map', {}).get(sp)
                if fp_time is None:
                    group['rear_foot_displacement_from_fp'] = np.nan
                    return group
                clean = group[['time', *rear_foot_cols]].dropna()
                if clean.empty or fp_time < clean['time'].min() or fp_time > clean['time'].max():
                    group['rear_foot_displacement_from_fp'] = np.nan
                    return group
                fp_pos = np.array([
                    np.interp(fp_time, clean['time'].to_numpy(), clean[col].to_numpy())
                    for col in rear_foot_cols
                ])
                pos = group[rear_foot_cols].to_numpy(dtype=float)
                group['rear_foot_displacement_from_fp'] = np.linalg.norm(pos - fp_pos, axis=1)
                return group

            def build_landmark_derived_ts():
                work = lm.copy()
                if 'centerofmass_linear_velocity' in derived_cols:
                    print("  Calculating center of mass forward velocity ...")

                    def add_centerofmass_velocity(group):
                        group = group.sort_values('time').copy()
                        dt = group['time'].diff().mean()
                        if pd.isna(dt) or dt == 0:
                            group['centerofmass_linear_velocity'] = np.nan
                            return group
                        group['centerofmass_linear_velocity'] = group['centerofmass_x'].diff() / dt
                        return group

                    work = pd.concat(
                        [add_centerofmass_velocity(group) for _, group in work.groupby('session_pitch', sort=False)],
                        ignore_index=True,
                    )
                if 'rear_foot_displacement_from_fp' in derived_cols:
                    print("  Calculating rear foot displacement from FP ...")
                    work = pd.concat(
                        [add_rear_foot_displacement(group) for _, group in work.groupby('session_pitch', sort=False)],
                        ignore_index=True,
                    )
                return work[['session_pitch', 'time', 'pkh_time', 'fp_10_time', 'fp_100_time', 'MER_time', 'BR_time', 'MIR_time', 'fp_poi_time', *derived_cols]]

            _CFG['derived_ts_data'] = get_cached_dataframe(
                'landmark_derived_ts',
                "landmark-derived time-series data",
                {'landmarks': lm_path},
                build_landmark_derived_ts,
            )
            _CFG['derived_cols'] = derived_cols
            derived_agg = aggregate_time_series_cached(_CFG['derived_ts_data'], derived_cols, "landmark-derived metrics", {'landmarks': lm_path}, 'landmark_derived_agg')
            if 'rear_foot_displacement_from_fp_br' in derived_agg.columns:
                derived_agg['rear_foot_displacement_fp_br'] = derived_agg['rear_foot_displacement_from_fp_br']
            overlap = [c for c in derived_agg.columns if c in poi.columns and c != 'session_pitch']
            if overlap: poi = poi.drop(columns=overlap)
            poi = poi.merge(derived_agg, on='session_pitch', how='left')
    else:
        print("Warning: landmarks.csv not found.")

    # Add Lead Knee Extension Velo to JV if it exists
    if 'jv_data' in _CFG:
        jv_df = _CFG['jv_data']
        jv_df['lead_knee_extension_velo'] = -jv_df['lead_knee_velo_x']
        # Re-aggregate to include the new derived column in POI
        # Use unique columns to avoid ValueError in groupby
        selected_cols = list(set(['session_pitch', 'time', 'lead_knee_extension_velo'] + [c for c in event_cols if c in jv_df.columns]))
        ext_agg = aggregate_time_series_cached(jv_df[selected_cols], ['lead_knee_extension_velo'], "lead knee extension", {'joint_velos': jv_path}, 'lead_knee_extension_agg')
        overlap = [c for c in ext_agg.columns if c in poi.columns and c != 'session_pitch']
        if overlap: poi = poi.drop(columns=overlap)
        poi = poi.merge(ext_agg, on='session_pitch', how='left')
        if 'lead_knee_extension_velo' not in _CFG['jv_cols']:
            _CFG['jv_cols'].append('lead_knee_extension_velo')



    # Calculate normalized HSS timing
    if 'torso_pelvis_angle_z' in _CFG.get('ja_cols', []) and 'fp_100_time' in _CFG['ja_data'].columns and 'BR_time' in _CFG['ja_data'].columns:
        def build_hss_timing_percent():
            print("  Calculating HSS timing percentage (fp_poi_time based) ...")
            hss_percent_list = []
            for sp, group in _CFG['ja_data'].groupby('session_pitch'):
                sp_str = str(sp)
                fp_time = _CFG.get('visual_fp_map', {}).get(sp_str)
                if fp_time is None:
                    fp_time = group['fp_poi_time'].iloc[0]

                br_time = group['BR_time'].iloc[0]
                if pd.isna(fp_time) or pd.isna(br_time) or br_time <= fp_time:
                    hss_percent_list.append({'session_pitch': sp, 'hss_timing_percent': np.nan})
                    continue
                window = group[(group['time'] >= fp_time - 0.2) & (group['time'] <= br_time)]
                if window.empty:
                    hss_percent_list.append({'session_pitch': sp, 'hss_timing_percent': np.nan})
                    continue
                peak_idx = window['torso_pelvis_angle_z'].idxmax()
                peak_time = window.loc[peak_idx, 'time']
                hss_percent = (peak_time - fp_time) / (br_time - fp_time) * 100
                hss_percent_list.append({'session_pitch': sp, 'hss_timing_percent': hss_percent})
            return pd.DataFrame(hss_percent_list)

        hss_df = get_cached_dataframe(
            'hss_timing_percent',
            "HSS timing percentage",
            {'joint_angles': ja_path},
            build_hss_timing_percent,
        )
        if 'hss_timing_percent' in poi.columns: poi = poi.drop(columns=['hss_timing_percent'])
        poi = poi.merge(hss_df, on='session_pitch', how='left')

    print(f"  Advanced Mode: Loaded {len(poi.columns)} total metrics.")

    # ── Numeric columns for regression ─────────────────
    skip_cols = ['session_pitch', 'session', 'p_throws', 'pitch_type',
                 'session_height_m', 'session_mass_kg']
    numeric_cols = [c for c in poi.columns
                    if c not in skip_cols]

    data_records = poi[numeric_cols].to_dict(orient='list')
    for key in data_records:
        data_records[key] = [
            None if (isinstance(v, float) and np.isnan(v)) else round(v, 4)
            for v in data_records[key]
        ]

    sp_list = poi['session_pitch'].astype(str).tolist()
    ht_list = [
        None if (isinstance(v, float) and np.isnan(v)) else round(v, 4)
        for v in poi['session_height_m'].tolist()
    ]
    c3d_exists = {sp: (sp in c3d_map) for sp in set(sp_list)}

    n_under6 = sum(1 for h in ht_list if h is not None and h < 1.8288)

    # ── Map session_pitch -> p_throws ──────────────────
    throws_map = {str(r['session_pitch']): r['p_throws'] for _, r in poi.iterrows()}

    # ── Temp directory for GIFs ────────────────────────
    temp_dir = ROOT / 'temp_gifs'
    temp_dir.mkdir(exist_ok=True)

    # ── Build HTML ─────────────────────────────────────
    html = _build_html(
        data_json  = json.dumps(data_records),
        cols_json  = json.dumps(numeric_cols),
        desc_json  = json.dumps(VAR_DESC),
        sign_json  = json.dumps(SIGN_DESC),
        ht_json    = json.dumps(ht_list),
        sp_json    = json.dumps(sp_list),
        c3d_json   = json.dumps(c3d_exists),
        ja_cols_json = json.dumps(_CFG.get('ja_cols', [])),
        jv_cols_json = json.dumps(_CFG.get('jv_cols', [])),
        ef_cols_json = json.dumps(_CFG.get('ef_cols', [])),
        fm_cols_json = json.dumps(_CFG.get('fm_cols', [])),
        lk_cols_json = json.dumps(_CFG.get('lk_cols', [])),
        fp_cols_json = json.dumps(_CFG.get('fp_cols', [])),
        derived_cols_json = json.dumps(_CFG.get('derived_cols', [])),
        n_total    = len(poi),
        n_under6   = n_under6,
        throws_json = json.dumps(throws_map),
    )

    # ── Save static HTML file ──────────────────────────
    html_path = ROOT / 'interactive_regression.html'
    with open(html_path, 'w', encoding='utf-8') as f:
        f.write(html)
    print(f"HTML saved to: {html_path}")

    # ── Configure & start server ───────────────────────
    _CFG['c3d_map'] = c3d_map
    _CFG['temp']    = temp_dir
    _CFG['html']    = html

    server = ThreadingHTTPServer(('127.0.0.1', 0), _Handler)
    port   = server.server_address[1]

    print(f"\n  Interactive Regression -> http://127.0.0.1:{port}")
    print("  Click data points to view pitching animation.")
    print("  Press Ctrl+C to stop.\n")

    webbrowser.open(f'http://127.0.0.1:{port}')

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down ...")
    finally:
        server.shutdown()
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)
            print("Temp GIF files cleaned up.")
        print("Done.")


if __name__ == "__main__":
    main()
