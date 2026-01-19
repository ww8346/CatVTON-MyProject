#!/usr/bin/env python3
"""
CatVTON 视频处理简化测试
快速验证视频处理流程
"""

import os
import sys
import cv2
import numpy as np
from PIL import Image
from pathlib import Path

def test_video_workflow():
    """测试视频处理工作流程"""
    print("🎬 测试视频处理工作流程")
    print("=" * 50)
    
    # 1. 测试视频读取
    print("1. 测试视频读取...")
    test_video = "/tmp/test_video.mp4"
    
    # 创建测试视频（如果不存在）
    if not os.path.exists(test_video):
        print("  创建测试视频...")
        # 创建一个简单的测试视频
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(test_video, fourcc, 30.0, (640, 480))
        
        for i in range(30):  # 30帧，1秒
            # 创建渐变帧
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            frame[:, :, 0] = int(i * 255 / 30)  # 蓝色渐变
            frame[:, :, 1] = 128  # 固定绿色
            frame[:, :, 2] = 255 - int(i * 255 / 30)  # 红色渐变
            out.write(frame)
        
        out.release()
        print(f"  测试视频已创建: {test_video}")
    
    # 2. 测试帧提取
    print("2. 测试帧提取...")
    frame_dir = Path("/tmp/test_frames")
    frame_dir.mkdir(exist_ok=True)
    
    cap = cv2.VideoCapture(test_video)
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # 保存每5帧
        if frame_count % 5 == 0:
            frame_path = frame_dir / f"frame_{frame_count:04d}.jpg"
            cv2.imwrite(str(frame_path), frame)
        
        frame_count += 1
    
    cap.release()
    print(f"  提取了 {len(list(frame_dir.glob('*.jpg')))} 帧")
    
    # 3. 测试图像处理
    print("3. 测试图像处理...")
    processed_dir = Path("/tmp/processed_frames")
    processed_dir.mkdir(exist_ok=True)
    
    for i, frame_file in enumerate(sorted(frame_dir.glob("*.jpg"))):
        # 简单处理：转换为灰度并保存
        img = Image.open(frame_file)
        gray_img = img.convert('L')
        processed_path = processed_dir / f"processed_{i:04d}.jpg"
        gray_img.save(processed_path)
    
    print(f"  处理了 {len(list(processed_dir.glob('*.jpg')))} 帧")
    
    # 4. 测试视频合成
    print("4. 测试视频合成...")
    output_video = "/tmp/output_test.mp4"
    
    frame_files = sorted(processed_dir.glob("*.jpg"))
    if frame_files:
        # 读取第一帧获取尺寸
        first_frame = cv2.imread(str(frame_files[0]))
        height, width = first_frame.shape[:2]
        
        # 创建视频
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_video, fourcc, 6.0, (width, height))
        
        for frame_file in frame_files:
            frame = cv2.imread(str(frame_file))
            out.write(frame)
        
        out.release()
        print(f"  输出视频: {output_video}")
        print(f"  视频尺寸: {width}x{height}")
    else:
        print("  没有找到处理的帧")
    
    print("=" * 50)
    print("✅ 视频处理工作流程测试完成！")
    print("")
    print("下一步:")
    print("1. 使用真实视频测试: python video_inference.py --video_path=your_video.mp4 --cloth_path=your_cloth.jpg")
    print("2. 调整参数优化处理速度和质量")
    print("3. 集成到安卓App中")

if __name__ == "__main__":
    test_video_workflow()
