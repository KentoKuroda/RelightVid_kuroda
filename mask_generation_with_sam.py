import os
import cv2
import numpy as np
import torch
import random
import argparse
from segment_anything import SamPredictor, sam_model_registry
import matplotlib.pyplot as plt

# ==== 設定 ====
SAM_CHECKPOINT = "sam_vit_h_4b8939.pth"  # SAMの重みファイル
MODEL_TYPE = "vit_h"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_video", type=str, default="assets/input/kuroda.mp4")
    parser.add_argument("--output_mask_dir", type=str, default="assets/mask/kuroda")
    return parser.parse_args()

def main():
    args = parse_arguments()
    input_video_path = args.input_video
    output_mask_dir = args.output_mask_dir

    # ==== SAMセットアップ ====
    sam = sam_model_registry[MODEL_TYPE](checkpoint=SAM_CHECKPOINT)
    predictor = SamPredictor(sam)
    sam.to(DEVICE)

    # ==== フレーム読み込み ====
    os.makedirs(output_mask_dir, exist_ok=True)
    cap = cv2.VideoCapture(input_video_path)
    frames = []
    ret = True
    while ret:
        ret, frame = cap.read()
        if ret:
            frames.append(frame)
    cap.release()
    print(f"Total {len(frames)} frames loaded.")

    # ==== 必要なら90度回転 ====
    print(frames[0].shape[0] < frames[0].shape[1])
    if frames[0].shape[0] < frames[0].shape[1]:  # 縦長なら横向きに修正
        print("Detected vertical video, rotating 90 degrees...")
        frames = [cv2.rotate(f, cv2.ROTATE_90_CLOCKWISE) for f in frames]

    # ==== ランダムなフレームを1枚表示 ====
    random_idx = random.randint(0, len(frames) - 1)
    random_frame = frames[random_idx]

    plt.imshow(cv2.cvtColor(random_frame, cv2.COLOR_BGR2RGB))
    plt.title(f"Random Frame #{random_idx}")
    plt.axis('off')
    plt.show()

    # ==== 最初のフレームでユーザーにクリックさせる ====
    init_frame = frames[0]
    click_coords = []

    def onclick(event):
        if event.xdata is not None and event.ydata is not None:
            click_coords.append([int(event.xdata), int(event.ydata)])
            print(f"Clicked: ({int(event.xdata)}, {int(event.ydata)})")

    # Matplotlibを使ってクリック受付（OpenCVではできない）
    fig, ax = plt.subplots()
    ax.imshow(cv2.cvtColor(init_frame, cv2.COLOR_BGR2RGB), aspect='equal')
    cid = fig.canvas.mpl_connect('button_press_event', onclick)
    plt.title("click some points to tell prompt to SAM and close the window.")
    plt.show()

    # ==== 全フレームに対して SAM を適用 ====
    input_points = np.array(click_coords)
    input_labels = np.ones(len(input_points))  # 1=foreground

    for idx, frame in enumerate(frames):
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        predictor.set_image(image_rgb)

        masks, scores, logits = predictor.predict(
            point_coords=input_points,
            point_labels=input_labels,
            multimask_output=False
        )

        mask = masks[0].astype(np.uint8) * 255  # 0 or 255
        mask_path = os.path.join(output_mask_dir, f"{idx:04}.png")

        # OpenCVでそのまま保存（回転なし）
        cv2.imwrite(mask_path, mask)

    print(f"Masks saved to: {output_mask_dir}")

if __name__ == '__main__':
    main()