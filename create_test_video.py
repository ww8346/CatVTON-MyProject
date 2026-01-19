import cv2
import numpy as np

# 创建测试视频
test_video = "test_input_video.mp4"
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(test_video, fourcc, 10.0, (512, 512))

# 创建5秒的视频（50帧）
for i in range(50):
    # 创建渐变背景
    frame = np.zeros((512, 512, 3), dtype=np.uint8)
    
    # 添加移动的矩形模拟人物
    x_offset = int(i * 5) % 300
    cv2.rectangle(frame, (50 + x_offset, 100), (200 + x_offset, 400), 
                 (255, 255, 255), -1)
    
    # 添加头部圆形
    cv2.circle(frame, (125 + x_offset, 80), 30, (255, 255, 255), -1)
    
    out.write(frame)

out.release()
print(f"创建了测试视频: {test_video} (50帧, 512x512)")
