#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Professional pitching motion visualization with complete skeleton structure.
"""

import ezc3d
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from mpl_toolkits.mplot3d.art3d import Line3D
import numpy as np
import os
import sys
from pathlib import Path

# Complete skeleton connections based on actual markers
SKELETON_CONNECTIONS = [
    # Spine and torso
    ('C7', 'CLAV'),
    ('CLAV', 'STRN'),
    ('STRN', 'T10'),
    ('T10', 'LASI'),
    ('T10', 'RASI'),
    ('LASI', 'RASI'),
    ('LASI', 'LPSI'),
    ('RASI', 'RPSI'),
    ('LPSI', 'RPSI'),
    
    # Head
    ('C7', 'RBAK'),
    ('LFHD', 'RFHD'),
    ('LBHD', 'RBHD'),
    ('LFHD', 'LBHD'),
    ('RFHD', 'RBHD'),
    
    # Right arm (throwing arm)
    ('CLAV', 'RSHO'),
    ('RSHO', 'RUPA'),
    ('RUPA', 'RELB'),
    ('RELB', 'RMELB'),
    ('RMELB', 'RFRM'),
    ('RFRM', 'RWRA'),
    ('RFRM', 'RWRB'),
    ('RWRA', 'RWRB'),
    ('RWRA', 'RFIN'),
    
    # Left arm (glove arm)
    ('CLAV', 'LSHO'),
    ('LSHO', 'LUPA'),
    ('LUPA', 'LELB'),
    ('LELB', 'LMELB'),
    ('LMELB', 'LFRM'),
    ('LFRM', 'LWRA'),
    ('LFRM', 'LWRB'),
    ('LWRA', 'LWRB'),
    ('LWRA', 'LFIN'),
    
    # Right leg (rear leg for RHP)
    ('RASI', 'RTHI'),
    ('RTHI', 'RKNE'),
    ('RKNE', 'RMKNE'),
    ('RMKNE', 'RTIB'),
    ('RTIB', 'RANK'),
    ('RANK', 'RMANK'),
    ('RMANK', 'RHEE'),
    ('RANK', 'RTOE'),
    ('RHEE', 'RTOE'),
    
    # Left leg (lead leg for RHP)
    ('LASI', 'LTHI'),
    ('LTHI', 'LKNE'),
    ('LKNE', 'LMKNE'),
    ('LMKNE', 'LTIB'),
    ('LTIB', 'LANK'),
    ('LANK', 'LMANK'),
    ('LMANK', 'LHEE'),
    ('LANK', 'LTOE'),
    ('LHEE', 'LTOE'),
]


def get_marker_index(labels, marker_name):
    """Get the index of a marker by name."""
    try:
        if isinstance(labels, np.ndarray):
            labels = labels.tolist()
        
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


def visualize_pitch_professional(c3d_path, output_path=None, skip_frames=2):
    """
    Create professional pitching motion visualization with complete skeleton.
    
    Args:
        c3d_path: Path to C3D file
        output_path: Output video path (if None, will show interactive window)
        skip_frames: Number of frames to skip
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
    
    # Extract data
    points = c['data']['points']
    n_markers = points.shape[1]
    n_frames = points.shape[2]
    frame_rate = c['header']['points']['frame_rate']
    labels = c['parameters']['POINT']['LABELS']['value']
    
    print(f"Data info: {n_markers} markers, {n_frames} frames, {frame_rate} Hz")
    
    # Create marker mapping
    marker_indices = {}
    for marker_name in set([conn[0] for conn in SKELETON_CONNECTIONS] + 
                           [conn[1] for conn in SKELETON_CONNECTIONS]):
        idx = get_marker_index(labels, marker_name)
        if idx is not None:
            marker_indices[marker_name] = idx
    
    print(f"Found {len(marker_indices)} skeleton markers")
    print(f"Creating {len(SKELETON_CONNECTIONS)} potential connections")
    
    # Calculate bounds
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
        margin = max_range * 1.3
    else:
        x_mid, y_mid, z_mid = 0, 0, 0
        margin = 1000
    
    # Setup plot with black background
    fig = plt.figure(figsize=(14, 10), facecolor='black')
    ax = fig.add_subplot(111, projection='3d', facecolor='black')
    
    file_name = os.path.basename(c3d_path)
    fig.suptitle(f'Pitching Motion Analysis\n{file_name}', 
                 fontsize=14, fontweight='bold', color='white')
    title_text = ax.set_title('Frame 0', color='white', fontsize=11)
    
    # Initial scatter (smaller points)
    x_data = points[0, :, 0]
    y_data = points[1, :, 0]
    z_data = points[2, :, 0]
    
    scat = ax.scatter(x_data, y_data, z_data, 
                     c='white', s=20, alpha=0.8, 
                     edgecolors='lightgray', linewidth=0.5)
    
    # Create skeleton lines
    skeleton_lines = []
    throwing_arm_lines = []  # Special color for throwing arm
    
    for conn in SKELETON_CONNECTIONS:
        marker1, marker2 = conn
        if marker1 in marker_indices and marker2 in marker_indices:
            idx1 = marker_indices[marker1]
            idx2 = marker_indices[marker2]
            
            x1, y1, z1 = points[0, idx1, 0], points[1, idx1, 0], points[2, idx1, 0]
            x2, y2, z2 = points[0, idx2, 0], points[1, idx2, 0], points[2, idx2, 0]
            
            if all([x1 != 0, x2 != 0, not np.isnan(x1), not np.isnan(x2)]):
                # Use red for throwing arm (right arm)
                is_throwing_arm = any(m in marker1 or m in marker2 
                                    for m in ['RSHO', 'RUPA', 'RELB', 'RFRM', 'RWRA', 'RWRB', 'RFIN'])
                
                if is_throwing_arm:
                    line, = ax.plot([x1, x2], [y1, y2], [z1, z2],
                                  'r-', linewidth=3, alpha=0.9)
                    throwing_arm_lines.append((line, idx1, idx2))
                else:
                    line, = ax.plot([x1, x2], [y1, y2], [z1, z2],
                                  'white', linewidth=2.5, alpha=0.9)
                    skeleton_lines.append((line, idx1, idx2))
    
    print(f"Created {len(skeleton_lines)} body connections")
    print(f"Created {len(throwing_arm_lines)} throwing arm connections")
    
    # Add ground plane grid
    ground_z = z_min - 50  # Slightly below lowest point
    
    # Create grid
    grid_size = margin * 1.5
    grid_spacing = 200  # mm
    
    x_grid = np.arange(x_mid - grid_size, x_mid + grid_size, grid_spacing)
    y_grid = np.arange(y_mid - grid_size, y_mid + grid_size, grid_spacing)
    
    # Draw grid lines
    for x in x_grid:
        ax.plot([x, x], [y_mid - grid_size, y_mid + grid_size], 
               [ground_z, ground_z], 'g-', alpha=0.3, linewidth=0.5)
    
    for y in y_grid:
        ax.plot([x_mid - grid_size, x_mid + grid_size], [y, y],
               [ground_z, ground_z], 'g-', alpha=0.3, linewidth=0.5)
    
    # Set axis properties
    ax.set_xlim([x_mid - margin, x_mid + margin])
    ax.set_ylim([y_mid - margin, y_mid + margin])
    ax.set_zlim([ground_z, z_mid + margin])
    
    ax.set_xlabel('X (mm)', fontsize=10, color='white')
    ax.set_ylabel('Y (mm)', fontsize=10, color='white')
    ax.set_zlabel('Z (mm)', fontsize=10, color='white')
    
    # Style axis
    ax.tick_params(colors='white', labelsize=8)
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor('gray')
    ax.yaxis.pane.set_edgecolor('gray')
    ax.zaxis.pane.set_edgecolor('gray')
    ax.grid(True, alpha=0.2, color='gray')
    
    # Side view from third base
    ax.view_init(elev=10, azim=90)
    
    # Animation update
    def update(frame):
        # Update scatter
        x = points[0, :, frame]
        y = points[1, :, frame]
        z = points[2, :, frame]
        scat._offsets3d = (x, y, z)
        
        # Update skeleton lines
        for line, idx1, idx2 in skeleton_lines:
            x1, y1, z1 = points[0, idx1, frame], points[1, idx1, frame], points[2, idx1, frame]
            x2, y2, z2 = points[0, idx2, frame], points[1, idx2, frame], points[2, idx2, frame]
            
            if all([x1 != 0, x2 != 0, not np.isnan(x1), not np.isnan(x2)]):
                line.set_data([x1, x2], [y1, y2])
                line.set_3d_properties([z1, z2])
                line.set_alpha(0.9)
            else:
                line.set_alpha(0.0)
        
        # Update throwing arm lines
        for line, idx1, idx2 in throwing_arm_lines:
            x1, y1, z1 = points[0, idx1, frame], points[1, idx1, frame], points[2, idx1, frame]
            x2, y2, z2 = points[0, idx2, frame], points[1, idx2, frame], points[2, idx2, frame]
            
            if all([x1 != 0, x2 != 0, not np.isnan(x1), not np.isnan(x2)]):
                line.set_data([x1, x2], [y1, y2])
                line.set_3d_properties([z1, z2])
                line.set_alpha(0.9)
            else:
                line.set_alpha(0.0)
        
        title_text.set_text(f'Frame {frame} / {n_frames} ({frame/frame_rate:.2f}s)')
        
        return [scat] + [line for line, _, _ in skeleton_lines] + \
               [line for line, _, _ in throwing_arm_lines] + [title_text]
    
    print("Generating animation...")
    interval = (1000 / frame_rate) * skip_frames
    
    ani = animation.FuncAnimation(
        fig, update,
        frames=range(0, n_frames, skip_frames),
        interval=interval,
        blit=False
    )
    
    if output_path:
        print(f"Saving video to: {output_path}")
        Writer = animation.writers['pillow']
        writer = Writer(fps=int(frame_rate/skip_frames), 
                       metadata=dict(artist='Baseball Biomechanics'))
        ani.save(output_path, writer=writer, dpi=100)
        print(f"Video saved successfully!")
    else:
        print("Showing interactive animation...")
        plt.show()
    
    plt.close()


def main():
    if len(sys.argv) < 2:
        print("Usage: python visualize_pitch_professional.py <c3d_path> [output_path]")
        return
    
    c3d_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else None
    
    visualize_pitch_professional(c3d_path, output_path, skip_frames=2)


if __name__ == "__main__":
    main()
