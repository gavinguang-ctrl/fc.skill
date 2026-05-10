# fc.skill

**Face Color Stabilize** — 基于人脸 ROI 的视频色温漂移修复工具。

针对视频中常见的"越到后面肤色越暖"问题,用 Haar Cascade 检测人脸,对 LAB A/B 通道做多项式 detrend + 首段均值锚定,生成逐帧校正量消除漂移。

## 快速上手

```bash
pip install opencv-python numpy
python scripts/smooth_color.py video.mp4 --face_anchor 2 --detrend_degree 3
```

输出 `video_smoothed.mp4`,带原音轨。

## 为什么不用全帧均值?

背景像素(墙面/服装/场景)会稀释人脸真实漂移信号。实测某素材上:

- 全帧 A 通道漂移 +3.26(肉眼轻微)
- 人脸 A 通道漂移 +8.56(肉眼明显)

用人脸 ROI 采样让算法盯紧肤色,校正量才够大。

## 原理

1. OpenCV Haar Cascade 每帧检测人脸 → 取中心 60% ROI
2. LAB 空间计算 A/B 通道均值 → 得到色温时间序列
3. 3 次多项式拟合 → `delta[t] = head_ref - trend(t)`
4. 61 帧滑动平滑 delta → 抑制 ROI 抖动
5. 对整帧 LAB A/B 施加位移校正 → ffmpeg 合音轨

L 通道不动(避免灰蒙蒙),只修色温色调。

## 参数一览

| 参数 | 默认 | 作用 |
|---|---|---|
| `--face_anchor N` | 0 | 首 N 秒作锚点,N=0 禁用人脸模式 |
| `--detrend_degree D` | 2 | 多项式阶数,1=线性,2=急升+平台,3=复杂形态 |
| `--window W` | 61 | delta 平滑窗口 |
| `--match_end_to_start` | off | 尾部混回首帧色温(首尾循环素材) |

## 附带工具

```bash
python scripts/extract_last_frame.py video.mp4
```

提取尾帧为 PNG,用于前后对比。支持 VFR/B-frame 视频(自动回退最多 30 帧)。

## 适用场景

- ✅ 镜头基本静止 + 单人出镜
- ✅ 10-60 秒短视频
- ✅ 系统性单调漂移(相机/AI 后期调色引起)
- ❌ 多人快切场景
- ❌ 真实光照变化(室内→室外)
- ❌ 瞬时跳色/闪烁

## License

MIT
