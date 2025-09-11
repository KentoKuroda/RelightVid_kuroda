import os
import cv2
import torch
import numpy as np
import random
import matplotlib.pyplot as plt
from torchvision import transforms
from PIL import Image
from moviepy.video.io.ImageSequenceClip import ImageSequenceClip

def clip_image(x, min=0., max=1.):
    """Clamp image tensor to [min, max]."""
    return torch.clamp(x, min=min, max=max)

def unnormalize(x):
    """Convert tensor from [-1, 1] to [0, 1]."""
    return (x + 1) / 2

def load_and_process_video(video_path, num_frame=90, crop_size=256, resize_bg=(480,270)):
    """Load and process the first num_frames of a video."""
    frames = []
    transform = transforms.Compose([
        # transforms.CenterCrop(crop_size),
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x * 2 - 1)
    ])
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video file: {video_path}")

    # ===== 最初のフレームで縦横を判定 =====
    ret, test_frame = cap.read()
    if not ret:
        raise RuntimeError("動画が読み込めませんでした")
    needs_rotation = test_frame.shape[1] > test_frame.shape[0]  # W > H → 回転必要
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # 最初に戻す

    for _ in range(num_frame):
        ret, frame = cap.read()
        if not ret:
            break

        # ==== フレームもマスクも縦向きになるように回転 ====
        if needs_rotation:
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # frames.append(transform(Image.fromarray(frame)))

        # ==== 背景だけ解像度を下げる ====
        if resize_bg is not None:
            frame = cv2.resize(frame, resize_bg)

        frames.append(transform(frame))

    cap.release()

    if len(frames) < num_frame:
        raise ValueError(f"Insufficient frames: expected {num_frame}, got {len(frames)}.")

    return torch.stack(frames)

def save_video_from_frames(image_pred, save_pth, fps=30):
    """Save tensor frames as a video."""
    frames = [
        (clip_image(unnormalize(image_pred[0][i].unsqueeze(0))) * 255)
        .squeeze(0).detach().cpu().permute(1, 2, 0).numpy().astype("uint8")
        for i in range(image_pred.shape[1])
    ]
    video_clip = ImageSequenceClip(frames, fps=fps)
    video_clip.write_videofile(save_pth, codec='libx264')
    print(f"Video saved to {save_pth}")

def apply_mask_to_video(video_path, mask_folder, num_frame=90, crop_size=256):
    cap = cv2.VideoCapture(video_path)
    frames = []
    frame_idx = 0

    transform = transforms.Compose([
        transforms.CenterCrop(crop_size),
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x * 2 - 1)  # Convert [0, 1] to [-1, 1]
    ])

    # ===== 最初のフレームで縦横を判定 =====
    ret, test_frame = cap.read()
    if not ret:
        raise RuntimeError("動画が読み込めませんでした")

    needs_rotation = test_frame.shape[1] > test_frame.shape[0]  # 横向きなら回転
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # 最初に戻す

    while len(frames) < num_frame:
        ret, frame = cap.read()
        if not ret:
            break

        mask_path = os.path.join(mask_folder, f"{frame_idx:04d}.png")
        if not os.path.exists(mask_path):
            frame_idx += 1
            continue

        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            frame_idx += 1
            continue

        # ==== 回転処理（動画フレームとマスク両方） ====
        if needs_rotation:
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mask_float = mask.astype(np.float32) / 255.0

        if mask_float.ndim == 2:
            mask_float = mask_float[:, :, None]  # (H, W) → (H, W, 1)

        gray_background = np.ones_like(frame, dtype=np.float32) * 128.0
        result_frame = frame.astype(np.float32) * mask_float + gray_background * (1.0 - mask_float)
        result_frame = np.clip(result_frame, 0, 255).astype(np.uint8)

        # ==== PILを経由せずTensor変換 ====
        # result_image = Image.fromarray(result_frame)
        # processed_frame = transform(result_image)
        if isinstance(result_frame, np.ndarray):
            result_frame = Image.fromarray(result_frame)

        processed_frame = transform(result_frame)
        frames.append(processed_frame)

        frame_idx += 1

    cap.release()

    if len(frames) < num_frame:
        raise ValueError(f"Insufficient frames: expected {num_frame}, got {len(frames)}.")

    return torch.stack(frames)