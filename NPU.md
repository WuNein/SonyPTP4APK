# MyA1 · Snapdragon 8 Elite / 8 Elite Gen 5 NPU 追踪与低延迟跟焦

面向骁龙 8 Elite / 8 Elite Gen 5（SM8750 HTP v79 / SM8850 HTP v81，不锁机型或 SoC 型号）的独立构建变体 `com.mya1.transfer.npu`（Android 12+，arm64-v8a，无网络权限）。普通版构建不打包 QNN 运行库与任何模型。

---

## 一、1.2.1 的三款模型

| 模型 | 输入尺寸 | 适用场景 |
| --- | --- | --- |
| EdgeTAM 五槽 | 768×512 | 点选任意物体。保留首帧、两份干扰物记忆、两份近期外观和三个候选掩膜 |
| YOLO26l（默认） | 960×640 | 识别常见类别，适合需要在多个目标间持续追踪的场景 |
| YOLO26s | 640×448 | 优先降低检测耗时 |

EdgeTAM 使用 FP16 图像编码器、W8A8 记忆编码器、W8A16 解码器和记忆注意力模块。两个 YOLO 模型使用混合精度量化。视频文件追踪使用 YOLO，实时取景支持全部三款模型。

Gradle 的 `stageNpuAssets` 只复制 `app/build.gradle` 中列出的资源。七个 ONNX 文件对应三款模型，其中 EdgeTAM 包含四个 HTP 模块和一个 CPU 点选提示编码器。模型文件保存在本地，不纳入 Git。

---

## 二、追踪、滤波与跟焦策略

- **四档跟焦速度（卡尔曼滤波 + 运动预测）**：
  - **柔和（120 ms）** / **均衡（50 ms）** / **灵敏（16 ms）** / **极速（0 ms 全帧率 + `SportAim` 速度前瞻）**。
  - 急停、明显反转或丢失重获时自动收敛速度，避免过冲；丢失目标后在扩大搜索区内结合类别与外观 Re-ID 特征（HSV + 空间梯度描述符）重新捕获。
- **EdgeTAM（Meta 2025）+ SAMURAI / DAM4SAM 双记忆库**：
  - 首次点选保留当前显示帧在推理线程直接建立记忆；追踪帧按时间节流提交 RAM（近期外观）与 DRM（干扰物）记忆槽，防止高帧率下记忆污染；遮挡/低置信度时冻结记忆并释放 S1，重现后自动重锁。
- **点位校正与提前移点**
  - EdgeTAM 在掩膜内匹配目标纹理，减少轮廓变化引起的重心漂移。目标重新锁定后重新建立参考。
  - 启用 USB Turbo、自由点或扩展点、极速并保持半按时，可靠的局部匹配可提前发起移点。完整模型继续逐帧校验，纹理不足、匹配不明确或帧过旧时等待完整结果。
- **多模式对焦协同**：
  - **点对焦 / 扩展点**：首次移点后保持 S1 半按，后续用 `0xD2DC` 高频移动对焦点；
  - **跟踪: 广域 / 区 / 中间**：支持直接点按拉起原厂触屏跟踪（`0xD2E4`），释放或点框外时自动撤防。

---

## 三、可选 Sony A1 USB Turbo AF 桥接（`0x92F0 / 0x92F1`）

搭配开启了 **`MENU → 设置 → 扩展设置 → USB高速跟焦 → 开`** 的 `Sony-A1-Plugin` 相机插件时，App 会自动探测并切换至 Turbo 通道（未开启或连接普通原厂机身时无感回退标准 PC Remote JPEG）：

- **`0x92F0`（`MYA1_GET_HMONI`）**：以 `600 KiB` 单 URB 直接拉取相机 `H_MONI` `640×426` UYVY 帧，支持 `SKIP_DUP` 64 字节重复帧跳过与 NEON UYVY→ARGB 转换，OnePlus 13 + Sony A1 实测稳定 **77–90 fps**（单帧 DMA `2–3 ms`，NEON `< 1 ms`）。
- **零额外往返 AF 顺路夹带 & `0x92F1`（`MYA1_SET_AF`）**：可将 AI 对焦坐标与实测框尺寸直接夹带在 `0x92F0` 参数中（或经 `0x92F1` 异步投递），夹带模式分别统计收帧到发起请求、解码及分析、排队和取帧事务耗时。相机没有单独返回该坐标生效的时间。
- **与原厂 120 Hz 跟踪协同（`Tracking:Wide` + `H8/H9/H10`）**：点击目标时先通过 `0xD2E4` 拉起原厂 120 Hz 跟踪框，跟踪中由相机侧 CP `H8/H9` 实时吸收手机 NPU 坐标微调；当原厂跟踪框偏离 AI 实测框或失锁时，CP `H10` 自动重锚定/重新拉起。

---

## 四、如何读延迟日志

- 自由点通过 `0xD2DC` 单独移点。每 60 次成功移点输出收帧到命令确认、解码及分析、排队和发令到确认的 P50、P95。各阶段分位数不能直接相加。
- 极速模式的提前移点计数表示每 120 个符合条件的跟踪帧中提前提交的次数。取景帧率、移点次数和镜头合焦速度是三个不同的指标。
- 夹带坐标的 `0x92F0` 只记录请求发起时间和取帧事务耗时。机身未单独返回坐标生效时间。

## 五、导出与构建

使用 JDK 17、Android SDK 35、Build Tools 35.0.0、NDK 27.3.13750724 和 `uv`。已有模型时可直接构建。重新导出 EdgeTAM 需要以下本地输入。

- `.npu/edgetam/EdgeTAM_repo/` 下的 SAM2 源码与 `sam2/configs/edgetam.yaml`
- `.npu/edgetam/edgetam.pt` 权重
- 已导出的 `app/src/npu/assets/edgetam_prompt.onnx`，或用于提取它的 `.npu/edgetam/float/edgetam-onnx-float/encoder_onnx/encoder.onnx`

```bash
# 1. 可选：编译 libjpeg-turbo 3.2.2 静态库（加速普通 PC Remote JPEG 解码）
mkdir -p .npu
curl -fL https://codeload.github.com/libjpeg-turbo/libjpeg-turbo/tar.gz/refs/tags/3.2.2 -o .npu/jpeg.tar.gz
python3 tools/build_jpeg.py .npu/jpeg.tar.gz

# 2. 导出三款模型到 app/src/npu/assets/
uv run --torch-backend cpu tools/export_npu.py head_s head_l_960
uv run --torch-backend cpu tools/export_edgetam_rect.py --size 768x512

# 3. 运行测试并构建 NPU 版
./gradlew -Pnpu=true testDebugUnitTest assembleDebug
```

> 去掉 `-Pnpu=true` 即构建不含 QNN 与模型的普通导图/遥控版 APK。分发前请自行核对 Ultralytics、Meta EdgeTAM 与 Qualcomm QNN 运行库的对应许可协议。
