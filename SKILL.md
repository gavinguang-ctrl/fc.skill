---
name: fc.skill
description: "Face Color Stabilize: 基于人脸 ROI 的视频色温漂移修复工具。对视频的肤色区域做多项式 detrend 并锚定到首段均值,消除\"越到后面越暖/越冷\"的系统性色温漂移。核心能力:Haar Cascade 人脸检测 + LAB A/B 通道 ROI 采样 + 2/3 次多项式 detrend + 首段 N 秒均值锚定。附带尾帧提取工具。触发关键词:\"色温统一\",\"色温稳定\",\"消除色温漂移\",\"人脸肤色偏色\",\"视频越到后面越暖\",\"face color stabilize\",\"smooth color\",\"detrend\"。"
---

# fc.skill — Face Color Stabilize

> 专治视频"越到后面肤色越暖/越冷"的单调色温漂移。基于人脸 ROI 而非全帧均值,避免背景稀释真实肤色漂移信号。

## 能解决什么问题

- 视频前段肤色正常,后段(尤其最后 10-15 秒)明显偏红/偏暖
- 相机或 AI 后期工具的自动白平衡逐步升温肤色
- 单调漂移(不是瞬时跳色——瞬时跳色用别的工具)

## 核心命令

```bash
python scripts/smooth_color.py video.mp4 --face_anchor 2 --detrend_degree 3
```

参数说明:
- `--face_anchor 2`:用视频前 2 秒(60 帧)的人脸平均色温作为锚点目标
- `--detrend_degree 3`:3 次多项式拟合色温趋势后取反,生成逐帧校正量

输出:同目录下 `<stem>_smoothed.mp4`,带原音轨。

## 工作流

1. **人脸检测**:OpenCV Haar Cascade(`haarcascade_frontalface_default.xml`,OpenCV 自带)逐帧检测,取最大人脸中心 60% 区域为 ROI
2. **LAB 采样**:对每帧 ROI 计算 LAB A/B 通道的均值+标准差,得到人脸色温时间序列
3. **多项式 detrend**:对 A/B 均值序列各自拟合 2/3 次多项式 `trend(t)`,计算校正量 `delta[t] = head_ref − trend(t)`,其中 `head_ref` 是首 N 秒人脸均值
4. **滑动窗口平滑**:对 delta 序列做 61 帧居中滑动平均(防止 ROI 瞬时抖动引入 spike)
5. **应用校正**:对整帧 LAB A/B 通道施加 `delta[t]` 平移(L 通道不动,避免灰蒙蒙)
6. **合音频**:ffmpeg 把原视频音轨合并到修正后的视频

## 参数进阶

| 参数 | 默认 | 说明 |
|---|---|---|
| `--face_anchor N` | `0` (禁用) | 启用人脸 ROI detrend,N 为首段参考秒数。不传此参数则退回普通时间平滑 |
| `--detrend_degree D` | `2` | 多项式阶数。线性漂移用 `1`;急升+平台形态用 `3`(推荐 ACT 类素材) |
| `--window W` | `61` | delta 平滑窗口帧数,越大越稳但响应越慢 |
| `--match_end_to_start` | 关 | 尾部线性混合回首帧色温,首尾循环素材适用 |
| `--blend_secs N` | `2.0` | match_end_to_start 模式下的尾部混合秒数 |

## 附带工具:提取尾帧

```bash
python scripts/extract_last_frame.py video.mp4
```

输出 `<stem>_last.png`。用于校验处理前后视频末帧色温是否一致。OpenCV 读取末帧,失败时自动向前回退最多 30 帧兼容 VFR/B-frame。

## 使用场景

**适合:**
- 镜头基本静止 + 单人出镜的口播/访谈/产品介绍类视频
- 肉眼可见"越到后面越暖"的系统性漂移
- 时长 10-60 秒的短视频素材

**不适合:**
- 多人快速切换场景(人脸检测率低于 50% 会自动回退)
- 真实场景色温变化(如从室内走到室外)——detrend 会把真实变化也抹平
- 瞬时跳色/闪烁——这类用时间序列平滑工具

## 效果验证(参考案例)

在 ACT ANIMATE.mp4 (30秒抖音素材)上:

| 指标 | 原视频 | detrend_degree=3 后 |
|---|---|---|
| 人脸 A 前-后 10s 暖度漂移 | +7.28 | +0.40 |
| 人脸 A 通道线性 r | +0.76 | +0.034 |
| 人脸后 3s 暖度 | +41.83 | +33.20 |

## 环境依赖

```bash
pip install opencv-python numpy
```

FFmpeg 需在系统 PATH 可用(用于合并音轨)。

## 故障排查

- **"人脸检测率 < 50%,回退到全帧模式"**:素材人脸不稳定,可能是侧脸/遮挡/黑屏开场。尝试跳过前几秒(手动裁剪视频开头)或检查是否适合本 skill
- **Windows 中文路径报错**:smooth_color.py 内置 ASCII 临时目录兜底,已自动处理
- **输出偏色过度**:降低 `--detrend_degree` 到 2 或 1,或减小 `--face_anchor` 到 1.0

## GitHub

https://github.com/gavinguang-ctrl/fc.skill
