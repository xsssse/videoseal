import os
import ffmpeg
import numpy as np
import subprocess
import torch
import tqdm

import videoseal
from videoseal.models import Videoseal
from videoseal.evals.metrics import bit_accuracy

def embed_video_clip(
    model: Videoseal, clip: np.ndarray, msgs: torch.Tensor
) -> np.ndarray:
    clip_tensor = torch.tensor(clip, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0 # NCHW: batch channel height width
    outputs = model.embed(
        clip_tensor, msgs=msgs, is_video=True, lowres_attenuation=True
    )
    # 提取视频帧张量
    processed_clip = outputs["imgs_w"]
    # 还原原始视频，255 numpy格式
    processed_clip = (processed_clip * 255.0).byte().permute(0, 2, 3, 1).numpy()
    return processed_clip


def embed_video(
    model: Videoseal, input_path: str, output_path: str, chunk_size: int, crf: int = 23
) -> None:
    # 使用ffmpeg读取视频
    probe = ffmpeg.probe(input_path)
    video_info = next(
        stream for stream in probe["streams"] if stream["codec_type"] == "video"
    )
    # 读视频宽度
    width = int(video_info["width"])
    # 读视频长度
    height = int(video_info["height"])

    fps = float(video_info["r_frame_rate"].split("/")[0]) / float(
        video_info["r_frame_rate"].split("/")[1]
    )
    codec = video_info["codec_name"]
    num_frames = int(probe["streams"][0]["nb_frames"]) # 总帧数

    # ffmpeg管道处理
    # Open the input video
    process1 = (
        ffmpeg.input(input_path)
        .output(
            "pipe:",
            format="rawvideo",
            pix_fmt="rgb24",
            s="{}x{}".format(width, height),
            r=fps,
        )
        .run_async(pipe_stdout=True, pipe_stderr=subprocess.PIPE)
    )

    process2 = (
        ffmpeg.input(
            "pipe:",
            format="rawvideo",
            pix_fmt="rgb24",
            s="{}x{}".format(width, height),
            r=fps,
        )
        .output(output_path, vcodec="libx264", pix_fmt="yuv420p", r=fps)
        .overwrite_output()
        .run_async(pipe_stdin=True, pipe_stderr=subprocess.PIPE)
    )

    # 嵌入msg定义{10101...}
    msgs = torch.tensor([[i % 2 for i in range(256)]]).float()
    with open(output_path.replace(".mp4", ".txt"), "w") as f:
        f.write("".join([str(int(msg.item())) for msg in msgs[0]]))

    # 每一帧处理嵌入
    frame_size = width * height * 3
    chunk = np.zeros((chunk_size, height, width, 3), dtype=np.uint8) # 缓存帧数
    frames_in_chunk = 0

    for in_bytes in tqdm.tqdm(
        iter(lambda: process1.stdout.read(frame_size), b""),
        total=num_frames,
        desc="Watermark embedding",
    ):
        # Convert bytes to frame and add to chunk
        frame = np.frombuffer(in_bytes, np.uint8).reshape([height, width, 3])
        chunk[frames_in_chunk] = frame
        frames_in_chunk += 1

        # chunk设置16 满16帧调用embed_video_clip处理
        if frames_in_chunk == chunk_size:
            # print(f"embedding at frame: {frame_idx}")
            processed_frames = embed_video_clip(model, chunk, msgs)
            process2.stdin.write(processed_frames.tobytes())
            frames_in_chunk = 0

    # Process final partial chunk if any
    if frames_in_chunk > 0:
        processed_frames = embed_video_clip(model, chunk[:frames_in_chunk], msgs)
        process2.stdin.write(processed_frames.tobytes())

    process1.stdout.close()
    process2.stdin.close()
    process1.wait()
    process2.wait()

    return msgs


def detect_video_clip(model: Videoseal, clip: np.ndarray) -> torch.Tensor:
    clip_tensor = torch.tensor(clip, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
    outputs = model.detect(clip_tensor, is_video=True)
    output_bits = outputs["preds"][
        :, 1:
    ]  # exclude the first which may be used for detection
    return output_bits


def detect_video(model: Videoseal, input_path: str, chunk_size: int, duration_sec: float = 1.0) -> torch.Tensor:
    # ffmpeg处理
    probe = ffmpeg.probe(input_path)
    video_info = next(
        stream for stream in probe["streams"] if stream["codec_type"] == "video"
    )
    width = int(video_info["width"])
    height = int(video_info["height"])

    # 获取 FPS 以计算帧数限制
    fps = float(video_info["r_frame_rate"].split("/")[0]) / float(video_info["r_frame_rate"].split("/")[1])
    num_frames = int(probe["streams"][0]["nb_frames"])

    # 计算目标帧数，例如 1.0 秒 * 30 FPS = 30 帧
    TARGET_FRAMES = int(fps * duration_sec)
    print(f"模式：只提取前 {duration_sec} 秒 ({TARGET_FRAMES} 帧) 的水印信号。")

    # Open the input video
    process1 = (
        ffmpeg.input(input_path)
        .output("pipe:", format="rawvideo", pix_fmt="rgb24")
        .run_async(pipe_stdout=True, pipe_stderr=subprocess.PIPE)
    )

    # Process the video
    frame_size = width * height * 3
    chunk = np.zeros((chunk_size, height, width, 3), dtype=np.uint8)
    frame_count = 0  # 计数当前 chunk 中的帧数
    frame_read_count = 0  # 计数已读取的总帧数
    soft_msgs = []
    pbar = tqdm.tqdm(total=TARGET_FRAMES, desc="Watermark extraction")  # 进度条限制到 TARGET_FRAMES

    # 循环条件改为读取帧数小于目标帧数
    while frame_read_count < TARGET_FRAMES:
        in_bytes = process1.stdout.read(frame_size)

        # 如果文件提前结束
        if not in_bytes:
            break

        frame = np.frombuffer(in_bytes, np.uint8).reshape([height, width, 3])
        chunk[frame_count] = frame
        frame_count += 1
        frame_read_count += 1  # 更新总读取帧数
        pbar.update(1)

        # Process chunk when full
        if frame_count == chunk_size:
            soft_msgs.append(detect_video_clip(model, chunk))
            frame_count = 0  # Reset frame index for the next chunk

    # Process final partial chunk if any
    if frame_count > 0:
        soft_msgs.append(detect_video_clip(model, chunk[:frame_count]))

    # 在达到目标帧数后，强制关闭 FFmpeg 进程以停止读取
    process1.stdout.close()
    process1.wait()

    soft_msgs = torch.cat(soft_msgs, dim=0)
    # 这里的平均操作只会在你读取的少数片段上进行
    soft_msgs = soft_msgs.mean(dim=0)
    return soft_msgs


def detect_video_jump(model: Videoseal, input_path: str, chunk_size: int, skip_frames: int = 5) -> torch.Tensor:
    # Read video dimensions
    probe = ffmpeg.probe(input_path)
    video_info = next(
        stream for stream in probe["streams"] if stream["codec_type"] == "video"
    )
    width = int(video_info["width"])
    height = int(video_info["height"])

    # 获取 FPS 和总帧数
    # fps = float(video_info["r_frame_rate"].split("/")[0]) / float(video_info["r_frame_rate"].split("/")[1])
    num_frames = int(probe["streams"][0]["nb_frames"])

    # 目标帧数现在是整个视频的总帧数
    TARGET_FRAMES = num_frames
    print(f"模式：处理整个视频 ({TARGET_FRAMES} 帧)。")
    print(f"启用跳帧：每 {skip_frames} 帧只处理 1 帧。")

    # Open the input video
    process1 = (
        ffmpeg.input(input_path)
        .output("pipe:", format="rawvideo", pix_fmt="rgb24")
        .run_async(pipe_stdout=True, pipe_stderr=subprocess.PIPE)
    )

    # Process the video
    frame_size = width * height * 3
    chunk = np.zeros((chunk_size, height, width, 3), dtype=np.uint8)
    frame_count_in_chunk = 0  # 计数当前 chunk 中待处理的帧数
    frame_read_count = 0  # 计数已读取的总帧数
    soft_msgs = []

    # 进度条显示总帧数
    pbar = tqdm.tqdm(total=TARGET_FRAMES, desc="Watermark extraction (Skipping)")

    # 【修改】循环条件改为 True，依赖管道结束
    while True:
        in_bytes = process1.stdout.read(frame_size)

        # 如果文件结束，退出循环
        if not in_bytes:
            pbar.close()
            break

        # 1. 每次循环必须读取帧数据，并更新总读取帧数
        frame = np.frombuffer(in_bytes, np.uint8).reshape([height, width, 3])
        frame_read_count += 1
        pbar.update(1)

        # 2. 【核心跳帧逻辑】判断是否处理该帧
        # (frame_read_count - 1) % skip_frames == 0 确保处理第 1, 6, 11... 帧
        if (frame_read_count - 1) % skip_frames == 0:

            # 只有被选中的帧才加入 chunk
            chunk[frame_count_in_chunk] = frame
            frame_count_in_chunk += 1

            # Process chunk when full
            if frame_count_in_chunk == chunk_size:
                soft_msgs.append(detect_video_clip(model, chunk))
                frame_count_in_chunk = 0  # Reset frame index for the next chunk

    # Process final partial chunk if any (只处理剩下的帧)
    if frame_count_in_chunk > 0:
        soft_msgs.append(detect_video_clip(model, chunk[:frame_count_in_chunk]))

    # 关闭 FFmpeg 进程
    process1.stdout.close()
    process1.wait()

    # 结果聚合：只对实际处理过的少数帧进行平均
    if not soft_msgs:
        print("警告：没有帧被处理。")
        return torch.tensor([])

    soft_msgs = torch.cat(soft_msgs, dim=0)

    frame_processed_count = soft_msgs.shape[0]
    soft_msgs = soft_msgs.mean(dim=0)

    print(f"最终处理帧数: {frame_processed_count} 帧。")
    return soft_msgs

