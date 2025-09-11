import cv2
import numpy as np
import argparse
import os
from glob import glob
import random

def compute_background_stats(video_path):
    """背景動画の1秒後から最後まででLab平均と標準偏差を算出"""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    skip_frames = int(fps)  # 最初の1秒分をスキップ
    frame_idx = 0
    means, stds = [], []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        if frame_idx <= skip_frames:
            continue  # 最初の1秒間は捨てる

        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype("float32")
        mean, std = cv2.meanStdDev(lab)
        means.append(mean.flatten())
        stds.append(std.flatten())

    cap.release()
    return np.mean(means, axis=0), np.mean(stds, axis=0)


def apply_color_transfer(frame, mean_fg, std_fg, mean_bg, std_bg):
    """前景を背景の色統計に合わせる"""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype("float32")
    result = (lab - mean_fg) / (std_fg + 1e-6) * std_bg + mean_bg
    result = np.clip(result, 0, 255).astype("uint8")
    return cv2.cvtColor(result, cv2.COLOR_LAB2BGR)


def compute_foreground_stats(video_path):
    """前景動画全体の平均と標準偏差（Lab空間）"""
    cap = cv2.VideoCapture(video_path)
    means, stds = [], []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype("float32")
        mean, std = cv2.meanStdDev(lab)
        means.append(mean.flatten())
        stds.append(std.flatten())
    cap.release()
    return np.mean(means, axis=0), np.mean(stds, axis=0)


def main(args):
    background_video = f"./assets/video_bg/recording_{args.background_type}.mp4"
    output_video = f"./outputs/relight_rulebase/{args.video_type}/{args.background_type}.mp4"
    foreground_video = f"./assets/input/{args.video_type}.mp4"
    mask_dir = f"./assets/mask/{args.video_type}"

    # 背景と前景の統計
    mean_bg, std_bg = compute_background_stats(background_video)
    mean_fg, std_fg = compute_foreground_stats(foreground_video)
    print("bg:", mean_bg, std_bg)

    # 入力動画
    cap_bg = cv2.VideoCapture(background_video)
    cap_fg = cv2.VideoCapture(foreground_video)

    fps = int(cap_bg.get(cv2.CAP_PROP_FPS))
    skip_frames = fps  # 最初の1秒をスキップ

    total_bg_frames = int(cap_bg.get(cv2.CAP_PROP_FRAME_COUNT))
    total_fg_frames = int(cap_fg.get(cv2.CAP_PROP_FRAME_COUNT))

    # 背景は1秒スキップするので、その分を減らす
    available_bg_frames = max(0, total_bg_frames - skip_frames)
    frame_count = min(available_bg_frames, total_fg_frames)

    # 出力設定 (1920x1080固定)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_video, fourcc, fps, (1080, 1920))

    # マスク
    mask_files = sorted(glob(os.path.join(mask_dir, "*.png")))

    # ズーム倍率（余白を残す）
    zoom_factor = 1.1
    shift_range = 20

    # --- 背景の最初の1秒をスキップ ---
    cap_bg.set(cv2.CAP_PROP_POS_FRAMES, skip_frames)

    dx, dy = 0, 0

    for i in range(frame_count):
        ret_bg, frame_bg = cap_bg.read()
        ret_fg, frame_fg = cap_fg.read()
        if not (ret_bg and ret_fg):
            break

        # 前景を90度右回転
        frame_fg = cv2.rotate(frame_fg, cv2.ROTATE_90_CLOCKWISE)

        # 背景を固定サイズに
        frame_bg = cv2.resize(frame_bg, (1080, 1920))

        # 前景とマスクを拡大
        h, w = 1920, 1080
        new_w, new_h = int(w * zoom_factor), int(h * zoom_factor)
        frame_fg = cv2.resize(frame_fg, (new_w, new_h))

        # マスク処理
        if i < len(mask_files):
            mask = cv2.imread(mask_files[i], cv2.IMREAD_GRAYSCALE)
            mask = cv2.resize(mask, (new_w, new_h))
            _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
        else:
            mask = np.ones((new_h, new_w), dtype=np.uint8) * 255

        # 手ブレ風シフト
        dx += random.randint(-2, 2)
        dy += random.randint(-2, 2)
        dx = np.clip(dx, -shift_range, shift_range)
        dy = np.clip(dy, -shift_range, shift_range)

        x1 = (new_w - w) // 2 + dx
        y1 = (new_h - h) // 2 + dy
        x1 = max(0, min(x1, new_w - w))
        y1 = max(0, min(y1, new_h - h))

        frame_fg = frame_fg[y1:y1 + h, x1:x1 + w]
        mask = mask[y1:y1 + h, x1:x1 + w]

        # 色調補正
        frame_fg_adj = apply_color_transfer(frame_fg, mean_fg, std_fg, mean_bg, std_bg)

        # 合成
        mask_3c = cv2.merge([mask, mask, mask]) / 255.0
        composite = (frame_fg_adj * mask_3c + frame_bg * (1 - mask_3c)).astype("uint8")
        out.write(composite)

    cap_bg.release()
    cap_fg.release()
    out.release()
    print("合成動画を保存しました:", output_video)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--background_type", type=str, default="day_sun")
    parser.add_argument("--video_type", type=str, default="tasuku_00070911_1143")
    args = parser.parse_args()
    main(args)
