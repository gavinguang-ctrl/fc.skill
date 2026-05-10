"""相邻帧色温平滑 - 对视频的 LAB 色温时间序列做滑动平均,消除跳色,不追固定参考帧。"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np


def analyze_series(video_path: str) -> np.ndarray:
    """Pass 1: 逐帧计算 LAB A/B 通道的均值和标准差,返回 shape=(T, 4) 时间序列。"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {video_path}")
    rows = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
            rows.append([
                lab[:, :, 1].mean(),
                lab[:, :, 2].mean(),
                lab[:, :, 1].std(),
                lab[:, :, 2].std(),
            ])
    finally:
        cap.release()
    if not rows:
        raise RuntimeError(f"视频无帧: {video_path}")
    return np.array(rows, dtype=np.float32)


def smooth_series(series: np.ndarray, window: int) -> np.ndarray:
    """对 4 条时间序列各自做居中滑动平均,返回同形状数组。窗口自动夹到序列长度;偶数窗口自动 +1 保持居中。"""
    t = len(series)
    if window < 1:
        window = 1
    if window > t:
        window = t
    if window % 2 == 0:
        window += 1
    kernel = np.ones(window, dtype=np.float32) / window
    out = np.empty_like(series)
    for c in range(series.shape[1]):
        out[:, c] = np.convolve(series[:, c], kernel, mode="same")
    # mode='same' 会在边缘因 zero-padding 拉低均值,用边缘复制 + 二次卷积修正
    # 简化方案:对前后 window//2 帧直接用原始值(校正量=0 → 不动这些帧),
    # 避免边缘假平均值把端点拉偏。
    half = window // 2
    if half > 0:
        out[:half] = series[:half]
        out[-half:] = series[-half:]
    return out


def merge_audio(original: str, video_no_audio: str, output: str):
    """用 FFmpeg 合并原始音轨到无音视频,重编码 x264 CRF 18。"""
    cmd = [
        "ffmpeg", "-y",
        "-i", video_no_audio,
        "-i", original,
        "-c:v", "libx264", "-crf", "18", "-preset", "medium",
        "-c:a", "aac", "-b:a", "192k",
        "-map", "0:v:0", "-map", "1:a:0?",
        "-movflags", "+faststart",
        output,
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)


def apply_smoothing(video_path: str, target: np.ndarray, output_path: str):
    """Pass 2: 读帧 → 算 dA/dB/a_ratio/b_ratio → 套 Reinhard 公式 → 写帧 → 合音轨。"""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    tmp_path = output_path + ".tmp.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(tmp_path, fourcc, fps, (w, h))

    try:
        idx = 0
        while idx < len(target):
            ok, frame = cap.read()
            if not ok:
                break
            lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
            cur_a = lab[:, :, 1].mean()
            cur_b = lab[:, :, 2].mean()
            cur_a_std = lab[:, :, 1].std()
            cur_b_std = lab[:, :, 2].std()

            t_a, t_b, t_a_std, t_b_std = target[idx]
            dA = t_a - cur_a
            dB = t_b - cur_b
            a_ratio = float(np.clip(t_a_std / max(cur_a_std, 0.01), 0.85, 1.15))
            b_ratio = float(np.clip(t_b_std / max(cur_b_std, 0.01), 0.85, 1.15))

            lab[:, :, 1] = (lab[:, :, 1] - cur_a) * a_ratio + cur_a + dA
            lab[:, :, 2] = (lab[:, :, 2] - cur_b) * b_ratio + cur_b + dB

            lab = np.clip(lab, 0, 255).astype(np.uint8)
            out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
            writer.write(out)
            idx += 1
    finally:
        writer.release()
        cap.release()

    try:
        merge_audio(video_path, tmp_path, output_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def analyze_face_series(video_path: str):
    """对每帧做人脸检测,取最大人脸中心 60% 区域,返回 LAB A/B 均值+std 时间序列。
    返回 (series shape=(T,4), mask shape=(T,) bool)。断检帧 series 记 NaN,mask=False。"""
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)
    if detector.empty():
        raise RuntimeError(f"无法加载 Haar Cascade: {cascade_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {video_path}")
    rows = []
    mask = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            h, w = gray.shape
            scale = 640 / w if w > 640 else 1.0
            small = cv2.resize(gray, (int(w * scale), int(h * scale))) if scale < 1.0 else gray
            faces = detector.detectMultiScale(small, scaleFactor=1.15, minNeighbors=5, minSize=(40, 40))
            if len(faces) > 0:
                fx, fy, fw, fh = max(faces, key=lambda r: r[2] * r[3])
                fx = int(fx / scale); fy = int(fy / scale)
                fw = int(fw / scale); fh = int(fh / scale)
                cx, cy = fx + fw // 2, fy + fh // 2
                rw, rh = int(fw * 0.3), int(fh * 0.3)
                y0 = max(0, cy - rh); y1 = min(frame.shape[0], cy + rh)
                x0 = max(0, cx - rw); x1 = min(frame.shape[1], cx + rw)
                roi = frame[y0:y1, x0:x1]
                if roi.size > 0:
                    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32)
                    rows.append([
                        lab[:, :, 1].mean(),
                        lab[:, :, 2].mean(),
                        lab[:, :, 1].std(),
                        lab[:, :, 2].std(),
                    ])
                    mask.append(True)
                    continue
            rows.append([np.nan, np.nan, np.nan, np.nan])
            mask.append(False)
    finally:
        cap.release()
    if not rows:
        raise RuntimeError(f"视频无帧: {video_path}")
    series = np.array(rows, dtype=np.float32)
    mask_arr = np.array(mask, dtype=bool)

    # 对 NaN 帧做线性插值填补
    if mask_arr.sum() > 0 and not mask_arr.all():
        xs = np.arange(len(series))
        for c in range(4):
            col = series[:, c]
            valid = ~np.isnan(col)
            series[:, c] = np.interp(xs, xs[valid], col[valid])
    return series, mask_arr


def detrend_and_anchor(face_series: np.ndarray, head_secs: float, fps: float, degree: int = 2) -> np.ndarray:
    """基于人脸序列算出每帧的 A/B 校正量 delta[t] shape=(T, 2)。
    数学: target[t] = head_ref + (face_series[t] - trend[t]),
          delta[t]  = target[t] - face_series[t] = head_ref - trend[t]。
    即每帧校正量只依赖拟合的趋势,不受瞬时噪声影响。"""
    t = len(face_series)
    head_frames = min(max(1, int(round(head_secs * fps))), t)
    head_ref = face_series[:head_frames, :2].mean(axis=0)  # (A, B)
    x = np.arange(t, dtype=np.float32)
    delta = np.zeros((t, 2), dtype=np.float32)
    for c in (0, 1):
        coeffs = np.polyfit(x, face_series[:, c], deg=degree)
        trend = np.polyval(coeffs, x)
        delta[:, c] = head_ref[c] - trend
    return delta


def smooth_delta(delta: np.ndarray, window: int) -> np.ndarray:
    """对 delta 序列每列做居中滑动平均,保护边缘。"""
    t = len(delta)
    if window < 1:
        window = 1
    if window > t:
        window = t
    if window % 2 == 0:
        window += 1
    kernel = np.ones(window, dtype=np.float32) / window
    out = np.empty_like(delta)
    for c in range(delta.shape[1]):
        out[:, c] = np.convolve(delta[:, c], kernel, mode="same")
    half = window // 2
    if half > 0:
        out[:half] = delta[:half]
        out[-half:] = delta[-half:]
    return out


def apply_delta(video_path: str, delta: np.ndarray, output_path: str):
    """Pass 2 (delta 版): 读帧 → 每帧 A/B 通道整体平移 dA/dB(保留对比度)→ 写帧 → 合音轨。
    人脸 detrend 路径不做 std 缩放(漂移不改变对比度),只做均值平移。"""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    tmp_path = output_path + ".tmp.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(tmp_path, fourcc, fps, (w, h))

    try:
        idx = 0
        while idx < len(delta):
            ok, frame = cap.read()
            if not ok:
                break
            lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
            dA = float(delta[idx, 0])
            dB = float(delta[idx, 1])
            lab[:, :, 1] += dA
            lab[:, :, 2] += dB
            lab = np.clip(lab, 0, 255).astype(np.uint8)
            out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
            writer.write(out)
            idx += 1
    finally:
        writer.release()
        cap.release()

    try:
        merge_audio(video_path, tmp_path, output_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def blend_tail_to_head(target: np.ndarray, series: np.ndarray, blend_frames: int) -> np.ndarray:
    """在 target 的最后 blend_frames 帧内,用线性权重把 target 拉向 series 首部平均值。
    权重 w 从 0 渐变到 1:帧 t 的 target' = (1-w) * target[t] + w * head_mean。
    这样尾帧的校正目标 ≈ 首帧色温,首尾差异被压到最小;平滑过渡避免突变。"""
    t = len(target)
    if blend_frames <= 0 or t < 2:
        return target
    blend_frames = min(blend_frames, t)
    # head_mean 取首部 min(blend_frames, t//4) 帧的 series 平均,作为"首帧色温"稳健估计
    head_n = max(1, min(blend_frames, t // 4 if t >= 4 else 1))
    head_mean = series[:head_n].mean(axis=0)
    out = target.copy()
    start = t - blend_frames
    for i in range(blend_frames):
        w = (i + 1) / blend_frames
        out[start + i] = (1 - w) * target[start + i] + w * head_mean
    return out


def smooth_single(video_path: str, output_path: str, window: int,
                  match_end_to_start: bool = False, blend_secs: float = 2.0,
                  face_anchor: float = 0.0, detrend_degree: int = 2):
    """串起 analyze → smooth → (optional tail-blend / face-detrend) → apply,包一层 Windows 中文路径 ASCII 临时目录。"""
    in_non_ascii = any(ord(c) > 127 for c in video_path)
    out_non_ascii = any(ord(c) > 127 for c in output_path)

    tmp_dir = tempfile.mkdtemp(prefix="smoothcolor_")
    try:
        work_in = video_path
        work_out = output_path
        if in_non_ascii:
            work_in = os.path.join(tmp_dir, "input.mp4")
            shutil.copy2(video_path, work_in)
        if out_non_ascii:
            work_out = os.path.join(tmp_dir, "output.mp4")

        # 路径 1: face_anchor 模式 - 基于人脸 ROI 的 detrend + delta 应用
        if face_anchor > 0:
            print(f"  人脸 ROI 分析...")
            face_series, mask = analyze_face_series(work_in)
            total = len(face_series)
            det_rate = mask.sum() / total if total else 0.0
            print(f"  总帧数: {total},人脸检测 {mask.sum()}/{total} ({det_rate*100:.1f}%)")
            if det_rate < 0.5:
                print(f"  警告: 人脸检测率 < 50%,回退到全帧模式")
            else:
                cap = cv2.VideoCapture(work_in)
                fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                cap.release()
                print(f"  {detrend_degree} 次 detrend + 锚定到首 {face_anchor}s 人脸均值...")
                delta = detrend_and_anchor(face_series, face_anchor, fps, degree=detrend_degree)
                delta = smooth_delta(delta, window)
                # 尾帧硬锚定:保证最后一帧人脸色温严格等于首段均值,首尾差异 = 0
                head_frames_n = min(max(1, int(round(face_anchor * fps))), total)
                head_ref = face_series[:head_frames_n, :2].mean(axis=0)
                delta[-1] = head_ref - face_series[-1, :2]
                print(f"  尾帧硬锚定: delta[-1] = head_ref - face[-1] = [{delta[-1, 0]:+.2f}, {delta[-1, 1]:+.2f}]")
                dA_range = (delta[:, 0].min(), delta[:, 0].max())
                dB_range = (delta[:, 1].min(), delta[:, 1].max())
                print(f"  校正量范围: dA [{dA_range[0]:+.2f}, {dA_range[1]:+.2f}], dB [{dB_range[0]:+.2f}, {dB_range[1]:+.2f}]")
                print(f"  应用人脸 detrend 校正...")
                apply_delta(work_in, delta, work_out)
                if work_out != output_path:
                    shutil.move(work_out, output_path)
                return

        # 路径 2: 原始全帧 smooth + 可选 tail blend
        print(f"  分析色温序列...")
        series = analyze_series(work_in)
        total = len(series)
        print(f"  总帧数: {total},平滑窗口: {min(window, total) if window % 2 else min(window, total)+1}")
        target = smooth_series(series, window)

        if match_end_to_start:
            cap = cv2.VideoCapture(work_in)
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            cap.release()
            blend_frames = int(round(blend_secs * fps))
            print(f"  尾部锚定到首帧色温,过渡 {blend_frames} 帧 (~{blend_secs}s)")
            target = blend_tail_to_head(target, series, blend_frames)

        print(f"  应用平滑校正...")
        apply_smoothing(work_in, target, work_out)

        if work_out != output_path:
            shutil.move(work_out, output_path)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def process_path(path: Path, window: int, output: str | None, output_dir: str | None,
                 match_end_to_start: bool = False, blend_secs: float = 2.0,
                 face_anchor: float = 0.0, detrend_degree: int = 2):
    if path.is_file():
        if output is None:
            output = str(path.parent / f"{path.stem}_smoothed.mp4")
        print(f"输入: {path}")
        print(f"输出: {output}\n")
        smooth_single(str(path), output, window, match_end_to_start, blend_secs, face_anchor, detrend_degree)
        print(f"\n完成! {output}")
        return

    if path.is_dir():
        videos = sorted(path.glob("*.mp4"))
        if not videos:
            print(f"目录无 MP4 文件: {path}")
            return
        out_dir = Path(output_dir) if output_dir else path / "output"
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"输入目录: {path}")
        print(f"输出目录: {out_dir}")
        print(f"找到 {len(videos)} 个视频\n")
        for i, v in enumerate(videos):
            out_path = out_dir / f"{v.stem}_smoothed.mp4"
            print(f"[{i+1}/{len(videos)}] {v.name}")
            smooth_single(str(v), str(out_path), window, match_end_to_start, blend_secs, face_anchor, detrend_degree)
            print(f"  -> {out_path.name}\n")
        print("全部完成!")
        return

    raise RuntimeError(f"路径不存在或不是文件/目录: {path}")


def main():
    interactive = len(sys.argv) <= 1
    if len(sys.argv) > 1:
        parser = argparse.ArgumentParser(description="相邻帧色温平滑(时间序列低通滤波)")
        parser.add_argument("path", help="视频文件或目录")
        parser.add_argument("--window", type=int, default=61, help="平滑窗口帧数 (默认 61,30fps 下约 2 秒)")
        parser.add_argument("--output", default=None, help="单文件模式的输出路径")
        parser.add_argument("--output_dir", default=None, help="目录模式的输出目录 (默认 <input_dir>/output)")
        parser.add_argument("--match_end_to_start", action="store_true", help="把尾部色温锚定到首帧,压到首尾差异最小")
        parser.add_argument("--blend_secs", type=float, default=2.0, help="尾部锚定的过渡时长秒数 (默认 2 秒)")
        parser.add_argument("--face_anchor", type=float, default=0.0, help="基于人脸 ROI detrend 并锚定到首 N 秒人脸均值 (0=禁用默认,推荐 2)")
        parser.add_argument("--detrend_degree", type=int, default=2, help="detrend 多项式阶数 (默认 2,线性漂移用 1,复杂漂移用 3)")
        args = parser.parse_args()
        path = Path(args.path)
        window = args.window
        output = args.output
        output_dir = args.output_dir
        match_end_to_start = args.match_end_to_start
        blend_secs = args.blend_secs
        face_anchor = args.face_anchor
        detrend_degree = args.detrend_degree
    else:
        print("=== 相邻帧色温平滑 ===\n")
        raw = input("请输入视频文件或目录 (或拖入): ").strip().strip('"')
        path = Path(raw)
        window = 61
        output = None
        output_dir = None
        match_end_to_start = False
        blend_secs = 2.0
        face_anchor = 0.0
        detrend_degree = 2

    def pause():
        if interactive:
            try:
                input("\n按回车退出...")
            except EOFError:
                pass

    if not path.exists():
        print(f"路径不存在: {path}")
        pause()
        sys.exit(1)

    process_path(path, window, output, output_dir, match_end_to_start, blend_secs, face_anchor, detrend_degree)
    pause()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n出错: {e}")
        import traceback
        traceback.print_exc()
        if len(sys.argv) <= 1:
            try:
                input("\n按回车退出...")
            except EOFError:
                pass
