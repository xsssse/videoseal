# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
Test with:
    python inference_streaming.py --input assets/videos/1.mp4 --output_dir outputs/
"""

import os
import ffmpeg
import numpy as np
import subprocess
import torch
import tqdm
import time

import videoseal
from videoseal.models import Videoseal
from videoseal.evals.metrics import bit_accuracy
from clip import embed_video_clip, embed_video, detect_video_clip, detect_video, detect_video_jump

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    video_model = videoseal.load("videoseal")
    video_model.eval()
    video_model.to(device)
    video_model.compile()

    # Create the output directory and path
    os.makedirs(args.output_dir, exist_ok=True)
    args.output = os.path.join(args.output_dir, os.path.basename(args.input))

    # Embed the video
    msgs_ori = embed_video(video_model, args.input, args.output, 16)
    print(f"Saved watermarked video to {args.output}")

    detect_start_time = time.time()

    # Detect the watermark in the video
    soft_msgs = detect_video_jump(video_model, args.output, 16)

    detect_end_time = time.time()
    detection_time = detect_end_time - detect_start_time

    print(f"Detection Time: {detection_time:.2f} seconds")

    # 1. 对软预测值进行硬解码 (阈值 > 0.5)
    hard_decoded_msg = (soft_msgs > 0.5).int().flatten().tolist()

    # 2. 将二进制列表转换为纯字符串
    extracted_msg_str = "".join(str(bit) for bit in hard_decoded_msg)

    # 3. 定义输出文件名 (例如: outputs/1_extracted_msg.txt)
    input_base_name = os.path.splitext(os.path.basename(args.input))[0]
    save_path = os.path.join(args.output_dir, f"{input_base_name}_extracted_msg.txt")

    # 4. 写入文件
    with open(save_path, "w") as f:
        f.write(extracted_msg_str)

    print(f"Extracted binary message saved to {save_path}")
    # ----------------------------------------------------

    bit_acc = bit_accuracy(soft_msgs, msgs_ori).item() * 100
    print(f"Binary message extracted with {bit_acc:.1f}% bit accuracy")


if __name__ == "__main__":

    import argparse
    import videoseal.utils as utils

    parser = argparse.ArgumentParser(description="Process a video with Video Seal")
    parser.add_argument("--input", type=str, help="Input video path")
    parser.add_argument(
        "--output_dir", type=str, help="Output directory", default="outputs"
    )
    parser.add_argument("--do_audio", type=utils.bool_inst, default=False)
    args = parser.parse_args()

    main(args)
