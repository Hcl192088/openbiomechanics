#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Visualize pitching motion with skeleton connections and save as video.
"""

import ezc3d
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from mpl_toolkits.mplot3d.art3d import Line3D
import numpy as np
import os
import sys
from pathlib import Path

# Define skeleton connections based on marker naming conventions
# This connects markers to form a humanoid skeleton
SKELETON_CONNECTIONS = [
    # Head and torso
    ('C7', 'CLAV'),
    ('CLAV', 'STRN'),
    ('STRN', 'T10'),
    ('T10', 'LASI'),
    ('T10', 'RASI'),
    ('LASI', 'RASI'),
    
    # Right arm (throwing arm for right-handed pitcher)
    ('CLAV', 'RSHO'),
    ('RSHO', 'RELB'),
    ('RELB', 'RWRA'),
    ('RWRA', 'RWRB'),
    ('RWRA', 'RMT2'),
    ('RWRA', 'RMT5'),
    
    # Left arm (glove arm for right-handed pitcher)
    ('CLAV', 'LSHO'),
    ('LSHO', 'LELB'),
    ('LELB', 'LWRA'),
    ('LWRA', 'LWRB'),
    ('LWRA', 'LMT2'),
    ('LWRA', 'LMT5'),
    
    # Right leg
    ('RASI', 'RASIS'),
    ('RASIS', 'RTHI'),
    ('RTHI', 'RKNE'),
    ('RKNE', 'RTIB'),
    ('RTIB', 'RANK'),
    ('RANK', 'RHEE'),
    ('RANK', 'RTOE'),
    
    # Left leg
    ('LASI', 'LASIS'),
    ('LASIS', 'LTHI'),
    ('LTHI', 'LKNE'),
    ('LKNE', 'LTIB'),
    ('LTIB', 'LANK'),
    ('LANK', 'LHEE'),
    ('LANK', 'LTOE'),
]


def get_marker_index(labels, marker_name):
    """Get the index of a marker by name."""
    try:
        # Convert labels to list if needed
        if isinstance(labels, np.ndarray):
            labels = labels.tolist()
        
        # Handle different label formats
        for i, label in enumerate(labels):
            if isinstance(label, bytes):
                label = label.decode('utf-8').strip()
            elif isinstance(label, str):
                label = label.strip()
            
            if label == marker_name:
                return i
    except:
        pass
    return None


def visualize_pitch_video(c3d_path, output_path=None, skip_frames=2):
    """
    Read C3D file and create 3D animation video with skeleton.
    
    Args:
        c3d_path: Path to C3D file
        output_path: Output video path (if None, will show interactive window)
        skip_frames: Number of frames to skip (for faster rendering)
    """
    if not os.path.exists(c3d_path):
        print(f"Error: File not found {c3d_path}")
        return
    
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
    
    print(f"Data info: {n_markers} markers, {n_frames} frames, {frame_rate} Hz")
    print(f"Marker labels: {labels[:10]}...")
    
    # Create marker name to index mapping
    marker_indices = {}
    for marker_name in set([conn[0] for conn in SKELETON_CONNECTIONS] + 
                           [conn[1] for conn in SKELETON_CONNECTIONS]):
        idx = get_marker_index(labels, marker_name)
        if idx is not None:
            marker_indices[marker_name] = idx
    
    print(f"Found {len(marker_indices)} skeleton markers")
    
    # Calculate global bounds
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
    
    # Setup plot
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    file_name = os.path.basename(c3d_path)
    fig.suptitle(f'Pitching Motion - {file_name}', fontsize=14, fontweight='bold')
    title_text = ax.set_title('Frame 0')
    
    # Initial scatter plot
    x_data = points[0, :, 0]
    y_data = points[1, :, 0]
    z_data = points[2, :, 0]
    
    scat = ax.scatter(x_data, y_data, z_data, c='red', s=30, alpha=0.6, edgecolors='black', linewidth=0.5)
    
    # Initial skeleton lines
    skeleton_lines = []
    for conn in SKELETON_CONNECTIONS:
        marker1, marker2 = conn
        if marker1 in marker_indices and marker2 in marker_indices:
            idx1 = marker_indices[marker1]
            idx2 = marker_indices[marker2]
            
            x1, y1, z1 = points[0, idx1, 0], points[1, idx1, 0], points[2, idx1, 0]
            x2, y2, z2 = points[0, idx2, 0], points[1, idx2, 0], points[2, idx2, 0]
            
            # Only draw line if both points are valid
            if all([x1 != 0, x2 != 0, not np.isnan(x1), not np.isnan(x2)]):
                line, = ax.plot([x1, x2], [y1, y2], [z1, z2], 
                              'b-', linewidth=2, alpha=0.7)
                skeleton_lines.append((line, idx1, idx2))
    
    print(f"Created {len(skeleton_lines)} skeleton connections")
    
    # Set axis limits
    ax.set_xlim([x_mid - margin, x_mid + margin])
    ax.set_ylim([y_mid - margin, y_mid + margin])
    ax.set_zlim([z_mid - margin, z_mid + margin])
    
    ax.set_xlabel('X (mm)', fontsize=10)
    ax.set_ylabel('Y (mm)', fontsize=10)
    ax.set_zlabel('Z (mm)', fontsize=10)
    
    # Set view angle - Side view from third base side
    # azim=0: looking along +X (from home towards 2nd base)
    # azim=90: looking along +Y (from 3rd base towards 1st base) - Side view
    # elev=10: slightly above horizontal
    ax.view_init(elev=10, azim=90)
    ax.grid(True, alpha=0.3)
    
    # Animation update function
    def update(frame):
        # Update scatter plot
        x = points[0, :, frame]
        y = points[1, :, frame]
        z = points[2, :, frame]
        scat._offsets3d = (x, y, z)
        
        # Update skeleton lines
        for line, idx1, idx2 in skeleton_lines:
            x1, y1, z1 = points[0, idx1, frame], points[1, idx1, frame], points[2, idx1, frame]
            x2, y2, z2 = points[0, idx2, frame], points[1, idx2, frame], points[2, idx2, frame]
            
            # Only update if both points are valid
            if all([x1 != 0, x2 != 0, not np.isnan(x1), not np.isnan(x2)]):
                line.set_data([x1, x2], [y1, y2])
                line.set_3d_properties([z1, z2])
                line.set_alpha(0.7)
            else:
                line.set_alpha(0.0)  # Hide invalid connections
        
        title_text.set_text(f'Frame {frame} / {n_frames}')
        return [scat] + [line for line, _, _ in skeleton_lines] + [title_text]
    
    print("Generating animation...")
    interval = (1000 / frame_rate) * skip_frames
    
    ani = animation.FuncAnimation(
        fig, update,
        frames=range(0, n_frames, skip_frames),
        interval=interval,
        blit=False
    )
    
    # Save or show
    if output_path:
        print(f"Saving video to: {output_path}")
        Writer = animation.writers['pillow']
        writer = Writer(fps=int(frame_rate/skip_frames), metadata=dict(artist='Baseball Pitching Analysis'))
        ani.save(output_path, writer=writer, dpi=100)
        print(f"Video saved successfully!")
    else:
        print("Showing interactive animation...")
        plt.show()
    
    plt.close()


def main():
    if len(sys.argv) < 2:
        print("Usage: python visualize_pitch_skeleton.py <c3d_path> [output_video_path]")
        print("\nExample:")
        print("  python visualize_pitch_skeleton.py path/to/pitch.c3d")
        print("  python visualize_pitch_skeleton.py path/to/pitch.c3d output.gif")
        return
    
    c3d_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else None
    
    visualize_pitch_video(c3d_path, output_path, skip_frames=2)


if __name__ == "__main__":
    main()
