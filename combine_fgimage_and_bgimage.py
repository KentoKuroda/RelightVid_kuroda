import argparse
import cv2
import os
import numpy as np

def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_fgvideo", type=str, default="assets/input/video_00070805_115837.mov")
    parser.add_argument("--input_mask", type=str, default="assets/mask/video_00070805_115837/0000.png")
    parser.add_argument("--input_bgimage", type=str, default="assets/image_bg/resized_2018_Shibuya_Crossing.jpg")
    parser.add_argument("--output_composite", type=str, default="outputs/composite.jpg")
    return parser.parse_args()

def rotate_if_needed(frame):
    # 横長なら90度左に回転して縦に戻す
    h, w = frame.shape[:2]
    if w > h:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    return frame

def center_crop_and_resize(image, target_width, target_height):
    h_img, w_img = image.shape[:2]
    y_start = max(0, (h_img - target_height) // 2)
    x_start = max(0, (w_img - target_width) // 2)
    cropped = image[y_start:y_start + target_height, x_start:x_start + target_width]
    if cropped.shape[:2] != (target_height, target_width):
        cropped = cv2.resize(cropped, (target_width, target_height))
    return cropped

def main():
    args = parse_arguments()
    width, height = 1080, 1920

    # 1. 動画から最初のフレームを取得
    cap = cv2.VideoCapture(args.input_fgvideo)
    ret, fg_frame = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError("動画の最初のフレームが読み込めませんでした")

    fg_frame = rotate_if_needed(fg_frame)
    fg_frame = cv2.resize(fg_frame, (width, height))

    # 2. マスク画像の読み込み
    mask = cv2.imread(args.input_mask, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError("マスク画像の読み込みに失敗しました")
    if mask.shape != (height, width):
        mask = cv2.resize(mask, (width, height))

    # 3. 背景画像の読み込みとリサイズ
    bg_image = cv2.imread(args.input_bgimage)
    if bg_image is None:
        raise ValueError("背景画像の読み込みに失敗しました")
    resized_bg = center_crop_and_resize(bg_image, width, height)

    # 4. 合成処理
    mask_normalized = mask.astype(np.float32) / 255.0
    mask_3ch = cv2.merge([mask_normalized]*3)

    fg_float = fg_frame.astype(np.float32)
    bg_float = resized_bg.astype(np.float32)

    composite = fg_float * mask_3ch + bg_float * (1 - mask_3ch)
    composite = composite.astype(np.uint8)

    # ⭐ 前景のみを保存（背景は黒）
    fg_only = (fg_float * mask_3ch).astype(np.uint8)
    output_fg_path = "outputs/foreground.jpg"
    cv2.imwrite(output_fg_path, fg_only)

    # 5. 保存
    os.makedirs(os.path.dirname(args.output_composite), exist_ok=True)
    cv2.imwrite(args.output_composite, composite)

    print(f"✅ 合成画像を保存しました: {args.output_composite}")
    print(f"✅ 前景画像を保存しました: {output_fg_path}")

if __name__ == '__main__':
    main()
