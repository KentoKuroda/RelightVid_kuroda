import argparse
import cv2
import os
import numpy as np

def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_fgvideo", type=str, default="assets/input/video_00070805_115837.mov")
    parser.add_argument("--fgvideo_mask_dir", type=str, default="assets/mask/video_00070805_115837")
    parser.add_argument("--input_bgvideo", type=str, default="assets/video_bg/20250830_handa.mp4")
    parser.add_argument("--output_path", type=str, default="outputs/combined_output_simple.mp4")
    return parser.parse_args()

def rotate_if_needed(frame):
    """iPhone動画が横向きで読み込まれる場合に縦に戻す"""
    h, w = frame.shape[:2]
    if w > h:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    return frame

def main():
    args = parse_arguments()

    # 固定の縦横サイズ（例: iPhone縦動画に合わせる）
    width = 1080
    height = 1920

    # 前景動画読み込み
    fg_cap = cv2.VideoCapture(args.input_fgvideo)
    fps = fg_cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(fg_cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # 背景動画読み込み
    bg_cap = cv2.VideoCapture(args.input_bgvideo)
    if not bg_cap.isOpened():
        raise ValueError("背景動画が読み込めませんでした")

    bg_frame_count = int(bg_cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # 出力動画準備
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_video = cv2.VideoWriter(args.output_path, fourcc, fps, (width, height))

    frame_idx = 0
    while True:
        ret_fg, fg_frame = fg_cap.read()
        if not ret_fg:
            break

        # 背景動画からフレーム取得（ループ再生する場合）
        ret_bg, bg_frame = bg_cap.read()
        if not ret_bg:
            # 背景動画が終わったら先頭に戻る
            bg_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret_bg, bg_frame = bg_cap.read()
            if not ret_bg:
                break  # 背景動画が壊れてる場合は終了

        # 回転補正
        fg_frame = rotate_if_needed(fg_frame)
        # bg_frame = rotate_if_needed(bg_frame)

        # リサイズ
        fg_frame = cv2.resize(fg_frame, (width, height))
        bg_frame = cv2.resize(bg_frame, (width, height))

        # マスク読み込み
        mask_filename = f"{frame_idx:04d}.png"
        mask_path = os.path.join(args.fgvideo_mask_dir, mask_filename)
        if not os.path.exists(mask_path):
            print(f"⚠️ マスクが見つかりません: {mask_path}")
            frame_idx += 1
            continue

        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            print(f"⚠️ マスク読み込み失敗: {mask_path}")
            frame_idx += 1
            continue

        if mask.shape != (height, width):
            mask = cv2.resize(mask, (width, height))

        # マスク正規化
        mask_normalized = mask.astype(np.float32) / 255.0
        mask_3ch = cv2.merge([mask_normalized] * 3)

        # 合成
        fg_float = fg_frame.astype(np.float32)
        bg_float = bg_frame.astype(np.float32)
        composite = fg_float * mask_3ch + bg_float * (1 - mask_3ch)
        composite = composite.astype(np.uint8)

        out_video.write(composite)
        frame_idx += 1

    fg_cap.release()
    bg_cap.release()
    out_video.release()
    print(f"✅ 動画の合成が完了しました: {args.output_path}")

if __name__ == "__main__":
    main()
