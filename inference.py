import os
import time
import torch
import argparse
from tqdm import tqdm
from torch.hub import download_url_to_file

from utils.load_utils import init_create_model
from pipelines.inference import RelightVidInference
from utils.video_utils import *

video_frames = []

def main(args):
    # Load model config and model
    relvid_model = init_create_model(args.config_path)
    relvid_model = relvid_model.to('cuda').half()

    # Setup inference pipeline
    inf_pipe = RelightVidInference(
        relvid_model.unet,
        scheduler='ddpm',
        num_ddim_steps=8
    )

    num_frame=60

    # Prepare input tensors
    fg_tensor = apply_mask_to_video(args.input, args.mask, num_frame=num_frame) #.cuda().unsqueeze(0).to(dtype=torch.float16)
    bg_tensor = load_and_process_video(args.bg_cond, num_frame=num_frame) #.cuda().unsqueeze(0).to(dtype=torch.float16)

    # process with only 1 frame
    for i in range(num_frame):
        fg_frame = fg_tensor[i].unsqueeze(0).unsqueeze(0).cuda().half()
        bg_frame = bg_tensor[i].unsqueeze(0).unsqueeze(0).cuda().half()

        cond_fg = relvid_model.encode_image_to_latent(fg_frame)
        cond_bg = relvid_model.encode_image_to_latent(bg_frame)
        cond = torch.cat((cond_fg, cond_bg), dim=2)

        # Text conditioning
        text_cond = relvid_model.encode_text([args.prompt])
        text_uncond = relvid_model.encode_text([''])

        latent = torch.randn_like(cond_fg)
        pred = inf_pipe(
            latent=latent.to(dtype=torch.float16),
            text_cond=text_cond.to(dtype=torch.float16),
            text_uncond=text_uncond.to(dtype=torch.float16),
            img_cond=cond.to(dtype=torch.float16),
            text_cfg=7.5,
            img_cfg=1.2,
        )['latent']
        image_pred = relvid_model.decode_latent_to_image(pred)

        save_video_frame(image_pred, i)  # 後で動画にまとめる

    finalize_video(args.output_path, fps=30)

    '''cond_fg_tensor = relvid_model.encode_image_to_latent(fg_tensor)
    cond_bg_tensor = relvid_model.encode_image_to_latent(bg_tensor)
    print('cond_fg_tensor:', cond_fg_tensor.shape)
    print('cond_bg_tensor:', cond_bg_tensor.shape)
    cond_tensor = torch.cat((cond_fg_tensor, cond_bg_tensor), dim=2)

    # Initialize latent tensor
    init_latent = torch.randn_like(cond_fg_tensor)

    # Convert to float16
    init_latent, text_cond, text_uncond, cond_tensor = (
        init_latent.to(dtype=torch.float16),
        text_cond.to(dtype=torch.float16),
        text_uncond.to(dtype=torch.float16),
        cond_tensor.to(dtype=torch.float16)
    )
    inf_pipe.unet.to(torch.float16)

    # Inference
    latent_pred = inf_pipe(
        latent=init_latent,
        text_cond=text_cond,
        text_uncond=text_uncond,
        img_cond=cond_tensor,
        text_cfg=7.5,
        img_cfg=1.2,
    )['latent']

    # Decode and save video
    image_pred = relvid_model.decode_latent_to_image(latent_pred)
    save_video_from_frames(image_pred, args.output_path)'''

def save_video_frame(image_pred, idx=None):
    """
    image_pred: torch.Tensor (B, F, C, H, W), 値は [-1, 1]
    """
    global video_frames

    arr = image_pred[0, 0].detach().cpu().numpy()  # → shape = (3, H, W)

    # (C, H, W) → (H, W, C)
    arr = arr.transpose(1, 2, 0)

    # [-1,1] → [0,255]
    arr = ((arr + 1) / 2.0 * 255).clip(0, 255).astype(np.uint8)

    # RGB → BGR (OpenCV 用)
    img_bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

    video_frames.append(img_bgr)

def finalize_video(output_path, fps=30):
    """全フレームをまとめて動画ファイルに保存"""
    global video_frames
    if len(video_frames) == 0:
        raise RuntimeError("保存するフレームがありません")

    h, w, _ = video_frames[0].shape
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # MP4保存
    out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    for frame in video_frames:
        out.write(frame)
    out.release()

    # メモリ解放
    video_frames = []

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="./assets/input/woman.mp4")
    parser.add_argument("--mask", type=str, default="./assets/mask/woman")
    parser.add_argument("--bg_cond", type=str, default="./assets/video_bg/universe1.mp4")
    parser.add_argument("--config_path", type=str, default="configs/inference_fbc.yaml")
    parser.add_argument("--output_path", type=str, default="output/woman_universe1.mp4")
    parser.add_argument("--prompt", type=str, default="change the background")

    args = parser.parse_args()
    main(args)
