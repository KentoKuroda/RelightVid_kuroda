import cv2
import numpy as np
import os
import argparse

def rotate_if_needed(frame):
    """iPhone動画が横向きで読み込まれる場合に縦に戻す"""
    h, w = frame.shape[:2]
    if w > h:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    return frame

def adjust_foreground_brightness(
    input_video_path: str,
    mask_dir: str,
    output_path: str,
    brightness_factor: float = 1.0
):
    # 固定の縦横サイズ（例: iPhone縦動画に合わせる）
    width = 1080
    height = 1920

    # 動画を読み込み
    cap = cv2.VideoCapture(input_video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"入力動画が開けません: {input_video_path}")

    # 動画情報を取得
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # 出力を常に縦長に（90度回転後のサイズを指定）
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # フレームごとに処理
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 必ず90度右回転
        frame = rotate_if_needed(frame)

        mask_path = os.path.join(mask_dir, f"{frame_idx:04d}.png")
        if not os.path.exists(mask_path):
            print(f"警告: マスクが見つかりません {mask_path}")
            break

        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            print(f"警告: マスクが読み込めません {mask_path}")
            break

        mask = cv2.resize(mask, (frame.shape[1], frame.shape[0]))
        mask_bool = mask > 127

        # 前景部分を取り出して輝度調整
        foreground = frame.copy()
        foreground[mask_bool] = np.clip(
            foreground[mask_bool].astype(np.float32) * brightness_factor,
            0, 255
        ).astype(np.uint8)

        # 背景は元のまま
        output_frame = frame.copy()
        output_frame[mask_bool] = foreground[mask_bool]

        out.write(output_frame)
        frame_idx += 1

    cap.release()
    out.release()
    print(f"処理完了: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Adjust foreground brightness in a video.")
    parser.add_argument("--input", type=str, help="入力動画ファイルのパス", default="./assets/input/video_00070805_115837.mov")
    parser.add_argument("--mask", type=str, help="マスク画像ディレクトリ", default="./assets/mask/video_00070805_115837")
    parser.add_argument("--output_dir", type=str, help="出力ディレクトリ", default="outputs/brightness.mp4")
    parser.add_argument("--brightness", type=int, nargs="+", help="255段階の輝度値を複数指定 (例: 200 220 240)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    for b in args.brightness:
        factor = b / 128.0  # 128を基準にスケーリング（例: 128=等倍, 255=約2倍）
        output_path = os.path.join(
            args.output_dir, f"output_foreground_brightness_{b}.mp4"
        )
        adjust_foreground_brightness(
            input_video_path=args.input,
            mask_dir=args.mask,
            output_path=output_path,
            brightness_factor=factor,
        )