import argparse
import cv2
import os
import numpy as np

def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_fgvideo", type=str, default="assets/input/kuroda.mp4")
    parser.add_argument("--fgvideo_mask_dir", type=str, default="assets/mask/kuroda")
    parser.add_argument("--input_bgimage", type=str, default="assets/input/bg.jpg")
    parser.add_argument("--output_path", type=str, default="outputs/combined_output.mp4")
    return parser.parse_args()

def rotate_if_needed(frame):
    # フレームが横長（1920x1080）なら縦向きに戻す（90度左回転）
    h, w = frame.shape[:2]
    if w > h:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE) # COUNTER
    return frame

def main():
    args = parse_arguments()

    # 固定の縦横サイズにする（マスクに合わせる）
    width = 1080
    height = 1920

    # 動画読み込み
    fg_cap = cv2.VideoCapture(args.input_fgvideo)
    fps = fg_cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(fg_cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # 背景画像の読み込み
    bg_image = cv2.imread(args.input_bgimage)
    if bg_image is None:
        raise ValueError("背景画像が読み込めませんでした")

    # 背景画像をトリミング・リサイズ（中心を切り抜く）
    h_bg, w_bg = bg_image.shape[:2]
    y_start = max(0, (h_bg - height) // 2)
    x_start = max(0, (w_bg - width) // 2)
    cropped_bg = bg_image[y_start:y_start + height, x_start:x_start + width]
    if cropped_bg.shape[:2] != (height, width):
        cropped_bg = cv2.resize(cropped_bg, (width, height))
    resized_bg = cropped_bg

    # 出力先の準備
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_video = cv2.VideoWriter(args.output_path, fourcc, fps, (width, height))

    # フレーム処理
    frame_idx = 0
    while True:
        ret, fg_frame = fg_cap.read()
        if not ret:
            break

        # 回転補正（iPhone動画が横向きで読み込まれる問題に対応）
        fg_frame = rotate_if_needed(fg_frame)

        # フレームサイズ調整（念のため）
        fg_frame = cv2.resize(fg_frame, (width, height))

        # マスクの読み込み
        mask_filename = f"{frame_idx:04d}.png"
        mask_path = os.path.join(args.fgvideo_mask_dir, mask_filename)

        if not os.path.exists(mask_path):
            print(f"マスクが見つかりません: {mask_path}")
            frame_idx += 1
            continue

        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            print(f"マスク読み込み失敗: {mask_path}")
            frame_idx += 1
            continue

        # サイズが合わない場合リサイズ
        if mask.shape != (height, width):
            mask = cv2.resize(mask, (width, height))

        # マスクを 0.0〜1.0 に正規化
        mask_normalized = mask.astype(np.float32) / 255.0
        mask_3ch = cv2.merge([mask_normalized] * 3)

        # 合成: 前景と背景をマスクで合成
        fg_float = fg_frame.astype(np.float32)
        bg_float = resized_bg.astype(np.float32)
        composite = fg_float * mask_3ch + bg_float * (1 - mask_3ch)
        composite = composite.astype(np.uint8)

        out_video.write(composite)
        frame_idx += 1

    fg_cap.release()
    out_video.release()
    print(f"✅ 動画の合成が完了しました: {args.output_path}")

if __name__ == '__main__':
    main()
