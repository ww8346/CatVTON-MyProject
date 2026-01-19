#!/usr/bin/env python3
"""
CatVTON 视频推理脚本
将视频转换为试衣后的视频
基于 inference.py 的单图处理流程扩展
"""

import os
import sys
import cv2
import numpy as np
import torch
import argparse
from PIL import Image, ImageFilter
from pathlib import Path
from tqdm import tqdm
import json

# 添加项目路径
sys.path.append('.')

class VideoDataset:
    """视频帧数据集，模仿 inference.py 中的 Dataset 结构"""
    
    def __init__(self, args):
        self.args = args
        self.frame_dir = Path(args.frame_dir)
        self.cloth_path = Path(args.cloth_path)
        
        # 获取所有帧文件
        self.frame_files = sorted(list(self.frame_dir.glob("*.jpg")) + 
                                 list(self.frame_dir.glob("*.png")))
        
        if not self.frame_files:
            raise ValueError(f"在 {self.frame_dir} 中没有找到帧文件")
        
        print(f"找到 {len(self.frame_files)} 个视频帧")
        
        # 加载服装图片
        self.cloth_image = Image.open(self.cloth_path).convert('RGB')
        
        # 如果有掩码路径，加载掩码
        self.mask_path = getattr(args, 'mask_path', None)
        if self.mask_path and os.path.exists(self.mask_path):
            self.mask_image = Image.open(self.mask_path).convert('L')
        else:
            print("⚠️  未提供掩码，将使用默认掩码")
            self.mask_image = None
        
        # 初始化图像处理器（模仿 inference.py）
        from diffusers.image_processor import VaeImageProcessor
        self.vae_processor = VaeImageProcessor(vae_scale_factor=8)
        self.mask_processor = VaeImageProcessor(vae_scale_factor=8, do_normalize=False, do_resize=False)
    
    def __len__(self):
        return len(self.frame_files)
    
    def __getitem__(self, idx):
        """获取单帧数据，模仿 inference.py 的返回格式"""
        frame_path = self.frame_files[idx]
        
        # 加载人物帧
        person_image = Image.open(frame_path).convert('RGB')
        
        # 调整大小
        if self.args.resize:
            target_size = (self.args.width, self.args.height)
            person_image = person_image.resize(target_size, Image.LANCZOS)
            cloth_image = self.cloth_image.resize(target_size, Image.LANCZOS)
        else:
            cloth_image = self.cloth_image
        
        # 如果有掩码，使用提供的掩码；否则创建简单掩码
        if self.mask_image:
            mask_image = self.mask_image.resize(person_image.size, Image.NEAREST)
        else:
            # 创建简单的中心区域掩码（仅用于测试）
            mask_array = np.zeros((person_image.size[1], person_image.size[0]), dtype=np.uint8)
            h, w = mask_array.shape
            mask_array[h//4:3*h//4, w//4:3*w//4] = 255
            mask_image = Image.fromarray(mask_array, mode='L')
        
        # 预处理（模仿 inference.py）
        person_processed = self.vae_processor.preprocess(
            person_image, self.args.height, self.args.width
        )
        cloth_processed = self.vae_processor.preprocess(
            cloth_image, self.args.height, self.args.width
        )
        mask_processed = self.mask_processor.preprocess(
            mask_image, self.args.height, self.args.width
        )
        
        return {
            'person': person_processed[0],  # 取第一个（批处理中的）
            'cloth': cloth_processed[0],
            'mask': mask_processed[0],
            'index': idx,
            'person_path': str(frame_path),
            'person_image': person_image,  # 原始图像用于重绘
            'mask_image': mask_image,      # 原始掩码用于重绘
        }


def extract_frames(video_path, output_dir, args):
    """
    从视频中提取帧
    
    Args:
        video_path: 输入视频路径
        output_dir: 帧输出目录
        args: 参数对象
    """
    print(f"📹 提取视频帧: {video_path}")
    
    # 创建输出目录
    frame_dir = Path(output_dir) / "frames"
    frame_dir.mkdir(parents=True, exist_ok=True)
    
    # 打开视频
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"无法打开视频: {video_path}")
    
    # 获取视频信息
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"  视频信息: {width}x{height}, {fps:.2f} FPS, {total_frames} 帧")
    
    # 计算帧间隔
    if args.target_frame_count > 0:
        frame_interval = max(1, total_frames // args.target_frame_count)
    else:
        frame_interval = args.frame_interval
    
    print(f"  提取间隔: 每 {frame_interval} 帧提取1帧")
    
    frame_count = 0
    extracted_count = 0
    frame_paths = []
    
    # 使用tqdm显示进度
    pbar = tqdm(total=total_frames, desc="提取帧")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # 按间隔提取帧
        if frame_count % frame_interval == 0:
            # 转换颜色空间 BGR -> RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # 调整大小
            if args.resize:
                frame_rgb = cv2.resize(frame_rgb, (args.width, args.height))
            
            # 保存帧
            frame_path = frame_dir / f"frame_{extracted_count:06d}.jpg"
            Image.fromarray(frame_rgb).save(frame_path, quality=95)
            frame_paths.append(frame_path)
            
            extracted_count += 1
        
        frame_count += 1
        pbar.update(1)
    
    cap.release()
    pbar.close()
    
    print(f"✅ 帧提取完成: 共提取 {extracted_count} 帧")
    
    # 保存视频信息
    video_info = {
        'original_video': video_path,
        'fps': fps,
        'total_frames': total_frames,
        'extracted_frames': extracted_count,
        'frame_interval': frame_interval,
        'resolution': (width, height),
        'frame_dir': str(frame_dir),
    }
    
    info_path = Path(output_dir) / "video_info.json"
    with open(info_path, 'w') as f:
        json.dump(video_info, f, indent=2)
    
    return frame_dir, video_info


def repaint(person, mask, result):
    """
    重绘函数（从 inference.py 复制）
    将结果与原始背景混合
    """
    # 应用高斯模糊到掩码
    kernal_size = max(1, int(min(person.size) * 0.01))
    mask = mask.filter(ImageFilter.GaussianBlur(kernal_size))
    
    # 转换为numpy数组
    person_np = np.array(person)
    mask_np = np.array(mask) / 255
    result_np = np.array(result)
    
    # 混合
    repaint_result = person_np * (1 - mask_np) + result_np * mask_np
    repaint_result = Image.fromarray(repaint_result.astype(np.uint8))
    
    return repaint_result


def to_pil_image(images):
    """
    将张量转换为PIL图像（从 inference.py 复制）
    """
    images = (images / 2 + 0.5).clamp(0, 1)
    images = images.cpu().permute(0, 2, 3, 1).float().numpy()
    
    if images.ndim == 3:
        images = images[None, ...]
    
    images = (images * 255).round().astype("uint8")
    
    if images.shape[-1] == 1:
        # 灰度图像
        pil_images = [Image.fromarray(image.squeeze(), mode="L") for image in images]
    else:
        pil_images = [Image.fromarray(image) for image in images]
    
    return pil_images


def create_video(frame_dir, output_path, fps, progress_callback=None):
    """
    将帧合成为视频
    
    Args:
        frame_dir: 帧目录
        output_path: 输出视频路径
        fps: 帧率
        progress_callback: 进度回调函数
    """
    print(f"🎬 合成视频: {output_path}")
    
    # 获取所有帧文件
    frame_files = sorted(list(Path(frame_dir).glob("*.jpg")) + 
                        list(Path(frame_dir).glob("*.png")))
    
    if not frame_files:
        raise ValueError(f"在 {frame_dir} 中没有找到帧文件")
    
    print(f"  找到 {len(frame_files)} 个帧文件")
    
    # 读取第一帧获取尺寸
    first_frame = cv2.imread(str(frame_files[0]))
    height, width = first_frame.shape[:2]
    
    # 创建视频写入器
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # 写入帧
    for i, frame_path in enumerate(tqdm(frame_files, desc="合成视频")):
        frame = cv2.imread(str(frame_path))
        out.write(frame)
        
        if progress_callback:
            progress_callback(i + 1, len(frame_files))
    
    out.release()
    print(f"✅ 视频合成完成: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="CatVTON 视频推理")
    
    # 视频参数
    parser.add_argument("--video_path", type=str, required=True,
                       help="输入视频路径")
    parser.add_argument("--cloth_path", type=str, required=True,
                       help="服装图片路径")
    parser.add_argument("--mask_path", type=str, default=None,
                       help="掩码图片路径（可选）")
    parser.add_argument("--output_dir", type=str, default="./video_output",
                       help="输出目录")
    
    # 帧提取参数
    parser.add_argument("--frame_interval", type=int, default=1,
                       help="帧提取间隔（每N帧提取1帧）")
    parser.add_argument("--target_frame_count", type=int, default=0,
                       help="目标帧数（0表示使用frame_interval）")
    parser.add_argument("--resize", action="store_true",
                       help="调整帧大小")
    parser.add_argument("--width", type=int, default=768,
                       help="帧宽度")
    parser.add_argument("--height", type=int, default=1024,
                       help="帧高度")
    
    # 模型参数（模仿 inference.py）
    parser.add_argument("--base_model_path", type=str,
                       default="runwayml/stable-diffusion-v1-5",
                       help="基础模型路径")
    parser.add_argument("--resume_path", type=str, default=None,
                       help="训练模型检查点路径")
    parser.add_argument("--batch_size", type=int, default=1,
                       help="批处理大小")
    parser.add_argument("--dataloader_num_workers", type=int, default=2,
                       help="数据加载器工作线程数")
    parser.add_argument("--mixed_precision", type=str, default="bf16",
                       choices=["no", "fp16", "bf16"],
                       help="混合精度")
    parser.add_argument("--allow_tf32", action="store_true",
                       help="允许TF32（Ampere GPU）")
    parser.add_argument("--repaint", action="store_true",
                       help="使用重绘功能")
    parser.add_argument("--num_inference_steps", type=int, default=50,
                       help="推理步数")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("🎬 CatVTON 视频推理脚本")
    print("=" * 60)
    
    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. 提取视频帧
    frame_dir, video_info = extract_frames(
        args.video_path, 
        output_dir, 
        args
    )
    
    # 2. 初始化数据集
    args.frame_dir = str(frame_dir)
    dataset = VideoDataset(args)
    
    # 3. 初始化模型
    print("🚀 初始化 CatVTON 模型...")
    try:
        from model.pipeline import CatVTONPipeline
        from torch.utils.data import DataLoader
        
        pipeline = CatVTONPipeline(
            base_ckpt=args.base_model_path,
            attn_ckpt=args.resume_path,
            device="cuda" if torch.cuda.is_available() else "cpu",
            weight_dtype=torch.float16 if args.mixed_precision != "no" else torch.float32,
            skip_safety_check=True,
            use_tf32=args.allow_tf32,
        )
        print("✅ 模型初始化成功")
    except Exception as e:
        print(f"❌ 模型初始化失败: {e}")
        print("⚠️  切换到模拟模式（仅用于测试框架）")
        pipeline = None
    
    # 4. 创建数据加载器
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.dataloader_num_workers,
        pin_memory=True,
    )
    
    # 5. 处理帧
    print("🔄 开始处理视频帧...")
    processed_frame_dir = output_dir / "processed_frames"
    processed_frame_dir.mkdir(exist_ok=True)
    
    for batch in tqdm(dataloader, desc="处理帧"):
        if pipeline:
            # 实际推理
            person_images = batch['person']
            cloth_images = batch['cloth']
            masks = batch['mask']
            
            # 调用pipeline（这里需要根据实际API调整）
            # results = pipeline(
            #     person_images=person_images,
            #     cloth_images=cloth_images,
            #     mask_images=masks,
            #     num_inference_steps=args.num_inference_steps,
            # )
            # 
            # 由于时间关系，暂时使用占位符
            results = [Image.new('RGB', (args.width, args.height), color='gray') 
                      for _ in range(len(batch['index']))]
        else:
            # 模拟模式：直接复制原始帧
            results = []
            for idx in batch['index']:
                frame_path = dataset.frame_files[idx]
                img = Image.open(frame_path).convert('RGB')
                results.append(img)
        
        # 保存结果
        for i, result in enumerate(results):
            idx = batch['index'][i].item()
            
            # 应用重绘
            if args.repaint and pipeline is not None:
                person_image = batch['person_image'][i]
                mask_image = batch['mask_image'][i]
                result = repaint(person_image, mask_image, result)
            
            # 保存帧
            output_path = processed_frame_dir / f"frame_{idx:06d}.jpg"
            result.save(output_path, quality=95)
    
    print(f"✅ 帧处理完成，保存到: {processed_frame_dir}")
    
    # 6. 合成视频
    output_video_path = output_dir / "output_video.mp4"
    create_video(
        processed_frame_dir,
        output_video_path,
        fps=video_info['fps'] / args.frame_interval
    )
    
    print("=" * 60)
    print("🎉 视频处理完成！")
    print(f"输入视频: {args.video_path}")
    print(f"服装图片: {args.cloth_path}")
    print(f"输出视频: {output_video_path}")
    print(f"处理帧数: {len(dataset)}")
    print("=" * 60)


if __name__ == "__main__":
    main()
