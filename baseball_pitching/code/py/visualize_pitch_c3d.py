import ezc3d
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np
import os
import sys

def visualize_pitch(c3d_path):
    """
    讀取 C3D 檔案並播放 3D 投球動作動畫
    """
    if not os.path.exists(c3d_path):
        print(f"錯誤: 找不到檔案 {c3d_path}")
        return

    print(f"正在讀取: {c3d_path} ...")
    try:
        c = ezc3d.c3d(c3d_path)
    except Exception as e:
        print(f"讀取 C3D 失敗: {e}")
        return

    # 提取點位數據 (Points)
    # 形狀通常是 (4, n_markers, n_frames)，其中 4 代表 X, Y, Z, Residual
    points = c['data']['points']
    n_markers = points.shape[1]
    n_frames = points.shape[2]
    frame_rate = c['header']['points']['frame_rate']
    
    # 取得標記點標籤
    labels = c['parameters']['POINT']['LABELS']['value']
    
    print(f"數據資訊: {n_markers} 個標記點, {n_frames} 幀, {frame_rate} Hz")
    print(f"標記點標籤 (前 10 個): {labels[:10]}")

    # 設定繪圖
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # 標題
    file_name = os.path.basename(c3d_path)
    fig.suptitle(f'Pitching Motion Reconstruction\n{file_name}', fontsize=14)
    title_text = ax.set_title('Frame 0')

    # 初始化散布圖 (使用第一幀)
    # points[0]=x, points[1]=y, points[2]=z
    # 使用全域範圍計算一次，不要每幀計算
    valid_mask = (points[0, :, :] != 0) & (~np.isnan(points[0, :, :]))
    
    # 檢查第一幀的有效點數量
    valid_points_frame0 = np.sum((points[0, :, 0] != 0) & (~np.isnan(points[0, :, 0])))
    print(f"第 0 幀有效點數量: {valid_points_frame0}")

    # 確保數據維度正確 (n_markers, 3)
    x_data = points[0, :, 0]
    y_data = points[1, :, 0]
    z_data = points[2, :, 0]
    
    # 畫出所有點
    scat = ax.scatter(x_data, y_data, z_data, c='blue', s=20, alpha=0.6)

    if np.any(valid_mask):
        # 使用所有幀的數據來計算邊界，確保整個動作都在畫面內
        all_x = points[0, :, :][valid_mask]
        all_y = points[1, :, :][valid_mask]
        all_z = points[2, :, :][valid_mask]
        
        x_min, x_max = np.nanmin(all_x), np.nanmax(all_x)
        y_min, y_max = np.nanmin(all_y), np.nanmax(all_y)
        z_min, z_max = np.nanmin(all_z), np.nanmax(all_z)
        
        # 計算中心點和最大範圍，使軸比例一致
        x_mid = (x_max + x_min) / 2
        y_mid = (y_max + y_min) / 2
        z_mid = (z_max + z_min) / 2
        
        max_range = max(x_max - x_min, y_max - y_min, z_max - z_min) / 2
        
        margin = max_range * 1.2 # 增加一點邊距
        
        ax.set_xlim([x_mid - margin, x_mid + margin])
        ax.set_ylim([y_mid - margin, y_mid + margin])
        ax.set_zlim([z_mid - margin, z_mid + margin])
    
    ax.set_xlabel('X (mm)')
    ax.set_ylabel('Y (mm)')
    ax.set_zlabel('Z (mm)')

    # 設定視角 (根據棒球場習慣調整)
    ax.view_init(elev=20, azim=45)

    # 動畫更新函數
    skip_frames = 2
    
    def update(frame):
        # 更新散布圖座標
        # 必須傳入 (n, 3) 的陣列或分別傳入 x, y, z
        x = points[0, :, frame]
        y = points[1, :, frame]
        z = points[2, :, frame]
        
        # scatter._offsets3d 預期是 (x, y, z) 的 tuple，每個元素是 array
        scat._offsets3d = (x, y, z)
        
        title_text.set_text(f'Frame {frame} / {n_frames}')
        return scat, title_text

    print("正在生成動畫視窗...")
    interval = (1000 / frame_rate) * skip_frames
    
    ani = animation.FuncAnimation(
        fig, update, 
        frames=range(0, n_frames, skip_frames), 
        interval=interval, 
        blit=False
    )

    plt.show()

if __name__ == "__main__":
    # 設定預設路徑
    default_file = os.path.join("baseball_pitching", "data", "c3d", "000002", "000002_003034_73_207_002_FF_809.c3d")
    
    target_file = default_file
    if len(sys.argv) > 1:
        target_file = sys.argv[1]
    
    if not os.path.exists(target_file):
        print(f"預設檔案 {target_file} 不存在，正在搜尋其他檔案...")
        data_dir = os.path.join("baseball_pitching", "data", "c3d")
        found = False
        for root, dirs, files in os.walk(data_dir):
            for file in files:
                if file.lower().endswith(".c3d"):
                    target_file = os.path.join(root, file)
                    found = True
                    break
            if found: break
    
    visualize_pitch(target_file)
