"""提取视频尾帧工具 - 输入单个视频，导出最后一帧为 PNG 图片"""

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np


def extract_last_frame(video_path: str, output_path: str):
    """读取视频最后一帧并保存为 PNG。定位失败时从末尾向前退帧 fallback。"""
    # cv2.VideoCapture 在 Windows 下对含中文的路径有兼容问题，先读 bytes 再传
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"无法打开视频: {video_path}")
    except Exception as e:
        raise RuntimeError(f"无法打开视频: {video_path} ({e})")

    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            raise RuntimeError("视频帧数为 0，可能不是有效视频文件")

        frame = None
        actual_idx = -1
        for back in range(30):
            idx = total - 1 - back
            if idx < 0:
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, f = cap.read()
            if ok and f is not None:
                frame = f
                actual_idx = idx
                break

        if frame is None:
            raise RuntimeError("定位末帧失败，已回退 30 帧仍读不到图像")

        # cv2.imwrite 在 Windows 下不支持含中文的路径，改用 imencode + 标准文件写入
        ok, buf = cv2.imencode(".png", frame)
        if not ok:
            raise RuntimeError("PNG 编码失败")
        with open(output_path, "wb") as fp:
            fp.write(buf.tobytes())

        h, w = frame.shape[:2]
        skipped = total - 1 - actual_idx
        msg = f"  分辨率: {w}x{h}，帧号: {actual_idx}/{total - 1}"
        if skipped > 0:
            msg += f" (回退 {skipped} 帧)"
        print(msg)
    finally:
        cap.release()


def main():
    interactive = len(sys.argv) <= 1

    if len(sys.argv) > 1:
        parser = argparse.ArgumentParser(description="提取视频尾帧")
        parser.add_argument("input", help="输入视频文件")
        parser.add_argument("--output", default=None, help="输出 PNG 路径 (默认 input 同目录/<stem>_last.png)")
        args = parser.parse_args()
        input_path = args.input
        output_path = args.output
    else:
        print("=== 提取视频尾帧 ===\n")
        input_path = input("请输入视频文件路径 (或拖入文件): ").strip().strip('"')
        output_path = None

    def pause():
        if interactive:
            input("\n按回车退出...")

    if not os.path.isfile(input_path):
        print(f"文件不存在: {input_path}")
        pause()
        sys.exit(1)

    if output_path is None:
        src = Path(input_path)
        output_path = str(src.parent / f"{src.stem}_last.png")

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    print(f"输入: {input_path}")
    print(f"输出: {output_path}")

    extract_last_frame(input_path, output_path)
    print(f"\n完成! 尾帧已保存到: {output_path}")
    pause()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n出错: {e}")
        import traceback
        traceback.print_exc()
        if len(sys.argv) <= 1:
            input("\n按回车退出...")
