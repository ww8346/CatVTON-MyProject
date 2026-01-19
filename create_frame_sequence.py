import os
import numpy as np
from PIL import Image, ImageDraw

# 加载原始人物图片
person_img = Image.open("quick_test_inputs/person.jpg")
cloth_img = Image.open("quick_test_inputs/cloth.jpg")

print(f"原始图片尺寸: {person_img.size}")

# 创建10个测试帧
for i in range(10):
    # 复制原始图片
    frame = person_img.copy()
    
    # 添加一个移动的标记，模拟视频中的变化
    draw = ImageDraw.Draw(frame)
    # 在图片上画一个移动的圆
    x_pos = 50 + i * 30
    draw.ellipse([x_pos, 50, x_pos+20, 70], fill='red', outline='white')
    
    # 保存帧
    frame_path = f"test_frames_sequence/frame_{i:03d}.jpg"
    frame.save(frame_path, quality=95)
    print(f"创建帧: {frame_path}")

print("图像序列创建完成！")
