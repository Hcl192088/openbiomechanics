#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
檢查landmarks數據結構
Check landmarks data structure
"""

import pandas as pd
import zipfile
import os

def check_landmarks_data():
    """檢查landmarks數據"""
    print("檢查landmarks數據...")
    
    # 檢查文件是否存在
    landmarks_path = 'baseball_pitching/data/full_sig/landmarks.zip'
    metadata_path = 'baseball_pitching/data/metadata.csv'
    
    print(f"Landmarks文件存在: {os.path.exists(landmarks_path)}")
    print(f"Metadata文件存在: {os.path.exists(metadata_path)}")
    
    if not os.path.exists(landmarks_path):
        print("landmarks.zip 文件不存在")
        return
    
    # 載入landmarks數據
    try:
        with zipfile.ZipFile(landmarks_path, 'r') as zf:
            landmarks_df = pd.read_csv(zf.open('landmarks.csv'))
        
        print(f"Landmarks數據載入成功")
        print(f"   數據形狀: {landmarks_df.shape}")
        print(f"   欄位數: {len(landmarks_df.columns)}")
        
        # 顯示前20個欄位
        print(f"\n前20個欄位:")
        for i, col in enumerate(landmarks_df.columns[:20]):
            print(f"   {i+1:2d}. {col}")
        
        # 檢查上肢相關欄位
        upper_limb_keywords = ['wrist', 'elbow', 'shoulder', 'hand']
        upper_limb_cols = []
        
        for keyword in upper_limb_keywords:
            matching_cols = [col for col in landmarks_df.columns if keyword.lower() in col.lower()]
            upper_limb_cols.extend(matching_cols)
        
        print(f"\n上肢相關欄位 ({len(upper_limb_cols)} 個):")
        for i, col in enumerate(upper_limb_cols):
            print(f"   {i+1:2d}. {col}")
        
        # 檢查數據樣本
        print(f"\n數據樣本 (前3行):")
        print(landmarks_df.head(3))
        
        # 檢查時間相關欄位
        time_cols = [col for col in landmarks_df.columns if 'time' in col.lower()]
        print(f"\n時間相關欄位 ({len(time_cols)} 個):")
        for col in time_cols:
            print(f"   - {col}")
        
        # 檢查是否有session_pitch欄位
        if 'session_pitch' in landmarks_df.columns:
            print(f"\n投球識別:")
            unique_pitches = landmarks_df['session_pitch'].nunique()
            print(f"   唯一投球數: {unique_pitches}")
            print(f"   投球範圍: {landmarks_df['session_pitch'].min()} - {landmarks_df['session_pitch'].max()}")
        
    except Exception as e:
        print(f"載入數據時發生錯誤: {e}")

if __name__ == "__main__":
    check_landmarks_data()
