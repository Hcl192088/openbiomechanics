#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Visualize Low GRF + High Knee Extension Pitches

Generate key frame images for two sample pitches from the low GRF + high knee extension group.
"""

import ezc3d
import matplotlib.pyplot as plt
import numpy as np
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PITCH_DIR = ROOT
DATA_DIR = PITCH_DIR / 'data' / 'c3d'
IMG_DIR = PITCH_DIR / 'imgs'
IMG_DIR.mkdir(parents=True, exist_ok=True)


def find_key_events(c3d_path):
    """Extract key event times from C3D file."""
    c = ezc3d.c3d(c3d_path)
    
    # Try to find event labels and times
    events = {}
    try:
        if 'EVENT' in c['parameters']:
            event_params = c['parameters']['EVENT']
            if 'LABELS' in event_params and 'TIMES' in event_params:
                labels = event_params['LABELS']['value']
                times = event_params['TIMES']['value']
                
                frame_rate = c['header']['points']['frame_rate']
                first_frame = c['header']['points']['first_frame']
                
                for label, time in zip(labels, times[1]):  # times[1] is the time values
                    frame_idx = int((time * frame_rate) - first_frame)
                    events[label] = frame_idx
    except:
        pass
    
    return events


def visualize_pitch_keyframes(c3d_path, output_prefix, session_pitch, speed):
    """
    Generate key frame images for a pitch.
    """
    if not os.path.exists(c3d_path):
        print(f"Error: File not found {c3d_path}")
        return
    
    print(f"\nProcessing: {session_pitch} ({speed} mph)")
    print(f"Reading: {c3d_path}")
    
    try:
        c = ezc3d.c3d(c3d_path)
    except Exception as e:
        print(f"Failed to read C3D: {e}")
        return
    
    # Extract point data
    points = c['data']['points']
    n_markers = points.shape[1]
    n_frames = points.shape[2]
    frame_rate = c['header']['points']['frame_rate']
    
    # Get marker labels
    labels = c['parameters']['POINT']['LABELS']['value']
    
    print(f"  Data info: {n_markers} markers, {n_frames} frames, {frame_rate} Hz")
    
    # Find key events
    events = find_key_events(c3d_path)
    print(f"  Events found: {list(events.keys())}")
    
    # Define key frames to visualize
    # If events not found, use percentage-based frames
    if events:
        key_frames = {
            'Start': 0,
            'Peak Knee Height': events.get('PKH', n_frames // 4),
            'Foot Plant': events.get('FP', n_frames // 2),
            'Max External Rotation': events.get('MER', int(n_frames * 0.6)),
            'Ball Release': events.get('BR', int(n_frames * 0.75)),
            'Follow Through': n_frames - 1
        }
    else:
        key_frames = {
            'Start': 0,
            'Peak Knee Height': n_frames // 4,
            'Foot Plant': n_frames // 2,
            'Max External Rotation': int(n_frames * 0.6),
            'Ball Release': int(n_frames * 0.75),
            'Follow Through': n_frames - 1
        }
    
    # Calculate global bounds for consistent view
    valid_mask = (points[0, :, :] != 0) & (~np.isnan(points[0, :, :]))
    if np.any(valid_mask):
        all_x = points[0, :, :][valid_mask]
        all_y = points[1, :, :][valid_mask]
        all_z = points[2, :, :][valid_mask]
        
        x_min, x_max = np.nanmin(all_x), np.nanmax(all_x)
        y_min, y_max = np.nanmin(all_y), np.nanmax(all_y)
        z_min, z_max = np.nanmin(all_z), np.nanmax(all_z)
        
        x_mid = (x_max + x_min) / 2
        y_mid = (y_max + y_min) / 2
        z_mid = (z_max + z_min) / 2
        
        max_range = max(x_max - x_min, y_max - y_min, z_max - z_min) / 2
        margin = max_range * 1.2
    else:
        x_mid, y_mid, z_mid = 0, 0, 0
        margin = 1000
    
    # Create figure with subplots for key frames
    fig = plt.figure(figsize=(20, 12))
    fig.suptitle(f'Low GRF + High Knee Extension Pitch: {session_pitch} ({speed} mph)\n'
                 f'Key Frames Visualization',
                 fontsize=16, fontweight='bold')
    
    for idx, (phase_name, frame_idx) in enumerate(key_frames.items(), 1):
        if frame_idx >= n_frames:
            frame_idx = n_frames - 1
        
        ax = fig.add_subplot(2, 3, idx, projection='3d')
        
        # Get data for this frame
        x_data = points[0, :, frame_idx]
        y_data = points[1, :, frame_idx]
        z_data = points[2, :, frame_idx]
        
        # Plot markers
        ax.scatter(x_data, y_data, z_data, c='red', s=30, alpha=0.7, edgecolors='black', linewidth=0.5)
        
        # Set consistent bounds
        ax.set_xlim([x_mid - margin, x_mid + margin])
        ax.set_ylim([y_mid - margin, y_mid + margin])
        ax.set_zlim([z_mid - margin, z_mid + margin])
        
        ax.set_xlabel('X (mm)', fontsize=9)
        ax.set_ylabel('Y (mm)', fontsize=9)
        ax.set_zlabel('Z (mm)', fontsize=9)
        
        # Set view angle
        ax.view_init(elev=15, azim=45)
        
        # Title for this subplot
        time_sec = frame_idx / frame_rate
        ax.set_title(f'{phase_name}\nFrame {frame_idx} ({time_sec:.2f}s)', 
                    fontsize=11, fontweight='bold')
        
        # Add grid
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save figure
    out_path = IMG_DIR / f'{output_prefix}_keyframes.png'
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"  Saved: {out_path}")
    plt.close()
    
    # Also create a side-by-side comparison view (front and side)
    fig2, axes = plt.subplots(1, 2, figsize=(16, 8), subplot_kw={'projection': '3d'})
    fig2.suptitle(f'{session_pitch} ({speed} mph) - Ball Release Position\n'
                  f'Low GRF + High Knee Extension',
                  fontsize=14, fontweight='bold')
    
    # Ball release frame
    br_frame = key_frames['Ball Release']
    if br_frame >= n_frames:
        br_frame = n_frames - 1
    
    x_data = points[0, :, br_frame]
    y_data = points[1, :, br_frame]
    z_data = points[2, :, br_frame]
    
    # Front view
    ax1 = axes[0]
    ax1.scatter(x_data, y_data, z_data, c='red', s=40, alpha=0.7, edgecolors='black', linewidth=0.5)
    ax1.set_xlim([x_mid - margin, x_mid + margin])
    ax1.set_ylim([y_mid - margin, y_mid + margin])
    ax1.set_zlim([z_mid - margin, z_mid + margin])
    ax1.set_xlabel('X (mm)')
    ax1.set_ylabel('Y (mm)')
    ax1.set_zlabel('Z (mm)')
    ax1.view_init(elev=0, azim=0)  # Front view
    ax1.set_title('Front View', fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # Side view
    ax2 = axes[1]
    ax2.scatter(x_data, y_data, z_data, c='red', s=40, alpha=0.7, edgecolors='black', linewidth=0.5)
    ax2.set_xlim([x_mid - margin, x_mid + margin])
    ax2.set_ylim([y_mid - margin, y_mid + margin])
    ax2.set_zlim([z_mid - margin, z_mid + margin])
    ax2.set_xlabel('X (mm)')
    ax2.set_ylabel('Y (mm)')
    ax2.set_zlabel('Z (mm)')
    ax2.view_init(elev=0, azim=90)  # Side view
    ax2.set_title('Side View', fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    out_path2 = IMG_DIR / f'{output_prefix}_ball_release.png'
    plt.savefig(out_path2, dpi=150, bbox_inches='tight')
    print(f"  Saved: {out_path2}")
    plt.close()


def main():
    print("="*80)
    print("Low GRF + High Knee Extension Pitch Visualization")
    print("="*80)
    
    # Define the two pitches to visualize
    pitches = [
        {
            'session_pitch': '1826_3',
            'filename': '000283_001826_75_201_007_FF_888.c3d',
            'user': '000283',
            'speed': '88.8 mph',
            'prefix': 'low_grf_pitch1_1826_3'
        },
        {
            'session_pitch': '3036_3',
            'filename': '001685_003036_73_200_003_FF_872.c3d',
            'user': '001685',
            'speed': '87.2 mph',
            'prefix': 'low_grf_pitch2_3036_3'
        }
    ]
    
    for pitch in pitches:
        c3d_path = DATA_DIR / pitch['user'] / pitch['filename']
        visualize_pitch_keyframes(
            str(c3d_path),
            pitch['prefix'],
            pitch['session_pitch'],
            pitch['speed']
        )
    
    print("\n" + "="*80)
    print("Visualization complete!")
    print("="*80)


if __name__ == '__main__':
    main()
