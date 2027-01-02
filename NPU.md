# MyA1 · Snapdragon 8 Elite / 8 Elite Gen 5 NPU 追踪与低延迟跟焦

面向骁龙 8 Elite / 8 Elite Gen 5（SM8750 HTP v79 / SM8850 HTP v81，不锁机型或 SoC 型号）的独立构建变体 `com.mya1.transfer.npu`（Android 12+，arm64-v8a，无网络权限）。普通版构建不打包 QNN 运行库与任何模型。

---

## 一、精简后的默认 4 款打包模型（可选 `-Pyoloe=true`）

已移除冗余与低性价比的 W8A16、26n/26m、半采样旧模型及 5 槽 768 中间档，同时将体积较大的自由词 **YOLOE-26l（~118 MB）保留源码但改为默认不打包**（按需传 `-Pyoloe=true` 即可重新纳入 APK），并剥离离线预编译模型无需用到的 `libQnnHtpPrepare.so`（`-37.7 MB`）与未上市 `V85` 库（`-5.8 MB`）：

| 菜单选项 | 底层资产 | 分辨率 / 量化 | 适用场景 |
| :--- | :--- | :--- | :--- |
| **EdgeTAM · 768×768 快速 · 3 槽记忆** | `src/npu/assets/edgetam768_{encoder,mem_enc,decoder}.onnx` + `edgetam768fast_mem_attn.onnx` + `edgetam_prompt.onnx` | `768×768` FP16 + 3 槽记忆 | 低延迟任意物体点击分割追踪（~17.9 ms） |
| **EdgeTAM · 1024×1024 最高精度** | `src/npu/assets/edgetam_{encoder,mem_enc,decoder,mem_attn}.onnx` + `edgetam_prompt.onnx` | `1024×1024` FP16 + 5 槽记忆 | 小目标、复杂背景与极限分割精度 |
| **YOLO26l · 960×640 混合 INT8** *(默认)* | `src/npu/assets/head_l_960.onnx` | `960×640` 混合 INT8（主干 QUInt8 / 检测头 QUInt16） | COCO 80 类高召回检测 + 外观 Re-ID，OnePlus 13 实测解码+推理中位数 ~6 ms |
| **YOLO26s · 640×448 混合 INT8 · 极低延迟** | `src/npu/assets/head_s.onnx` | `640×448` 混合 INT8（UINT8 NHWC 直传） | 超低延迟场景（HTP 推理 ~1.5–1.8 ms） |
| **YOLOE-26l · 960×640 混合 INT8** *(可选 `-Pyoloe=true`)* | `src/yoloe/assets/yoloe26l_960_int8.onnx` + `yoloe_clip_text.onnx` + `yoloe26l_reprta.onnx` + `clip_bpe.bin` | `960×640` 混合 INT8 + MobileCLIP2-B | 源码保留、默认不打进 APK；需要自由词开放检测时加 `-Pyoloe=true` 编译即可 |

> 所有模型在 APK 中以非压缩方式存储并直接 `mmap` 到 ORT/QNN HTP v79，禁用 CPU 回退（`session.disable_cpu_ep_fallback=1`）。模型文件默认不纳入 Git，按需由下方脚本导出至 `app/src/npu/assets/`。

---

## 二、追踪、滤波与跟焦策略

- **四档跟焦速度（卡尔曼滤波 + 运动预测）**：
  - **柔和（120 ms）** / **均衡（50 ms）** / **灵敏（16 ms）** / **极速（0 ms 全帧率 + `SportAim` 速度前瞻）**。
  - 急停、明显反转或丢失重获时自动收敛速度，避免过冲；丢失目标后在扩大搜索区内结合类别与外观 Re-ID 特征（HSV + 空间梯度描述符）重新捕获。
- **EdgeTAM（Meta 2025）+ SAMURAI / DAM4SAM 双记忆库**：
  - 首次点选保留当前显示帧在推理线程直接建立记忆；追踪帧按时间节流提交 RAM（近期外观）与 DRM（干扰物）记忆槽，防止高帧率下记忆污染；遮挡/低置信度时冻结记忆并释放 S1，重现后自动重锁。
- **多模式对焦协同**：
  - **点对焦 / 扩展点**：首次移点后保持 S1 半按，后续用 `0xD2DC` 高频移动对焦点；
  - **跟踪: 广域 / 区 / 中间**：支持直接点按拉起原厂触屏跟踪（`0xD2E4`），释放或点框外时自动撤防。

---

## 三、可选 Sony A1 USB Turbo AF 桥接（`0x92F0 / 0x92F1`）

搭配开启了 **`MENU → 设置 → 扩展设置 → USB高速跟焦 → 开`** 的 `Sony-A1-Plugin` 相机插件时，App 会自动探测并切换至 Turbo 通道（未开启或连接普通原厂机身时无感回退标准 PC Remote JPEG）：

- **`0x92F0`（`MYA1_GET_HMONI`）**：以 `600 KiB` 单 URB 直接拉取相机 `H_MONI` `640×426` UYVY 帧，支持 `SKIP_DUP` 64 字节重复帧跳过与 NEON UYVY→ARGB 转换，OnePlus 13 + Sony A1 实测稳定 **77–90 fps**（单帧 DMA `2–3 ms`，NEON `< 1 ms`）。
- **零额外往返 AF 顺路夹带 & `0x92F1`（`MYA1_SET_AF`）**：可将 AI 对焦坐标与实测框尺寸直接夹带在 `0x92F0` 参数中（或经 `0x92F1` 异步投递），手机端发送至相机确认 P50 约 **1.0 ms**，完整「收帧→推理→确认」P50 约 **13.0 ms**（YOLO26l 960）。
- **与原厂 120 Hz 跟踪协同（`Tracking:Wide` + `H8/H9/H10`）**：点击目标时先通过 `0xD2E4` 拉起原厂 120 Hz 跟踪框，跟踪中由相机侧 CP `H8/H9` 实时吸收手机 NPU 坐标微调；当原厂跟踪框偏离 AI 实测框或失锁时，CP `H10` 自动重锚定/重新拉起。

---

## 四、实机基准参考（OnePlus 13 / OPD2413，SM8750 HTP v79）

- **EdgeTAM 768（64 帧水平平移合成回放）**：
  - FP16 五槽：编码 `6.15 ms`，注意力 `7.22 ms`，整帧 `18.97 ms`，平均水平误差 `3.47 px`；
  - FP16 三槽（快速）：编码 `6.12 ms`，注意力 `6.28 ms`，整帧 `17.89 ms`，平均水平误差 `4.09 px`。
  - *(已验证 W8A16 编码器虽能将特征余弦相似度修至 0.965–0.982，但回放漂移 `38.29 px`，因此已移除 W8A16，仅保留 FP16 编码器。)*
- **YOLO26s 混合 INT8（640×448，双线程 NEON 预处理）**：120 Hz 3600 帧模拟输入，HTP 推理 P50 **`1.71 ms`**，整帧 P50 **`2.44 ms`** / P95 **`2.77 ms`**，超过 `8.33 ms` 次数为 `0`。
- **Sony A1 USB Turbo 实机联动（OnePlus 13 + YOLO26l 960 INT8）**：取景流 **`77.8–89.8 fps`**（`urb=600KB`，0 丢帧），60 次移点中位数：收帧到确认 **`13.0 ms`**，解码及分析 **`6.0 ms`**，发令到确认 **`1.0 ms`**。

---

## 五、导出模型与重新构建

环境要求：Linux x86_64（模型导出）、`uv`、JDK 17、Android SDK 35（`build-tools;35.0.0`）与 NDK `27.3.13750724`。

```bash
# 1. 可选：编译 libjpeg-turbo 3.2.2 静态库（加速普通 PC Remote JPEG 解码）
mkdir -p .npu
curl -fL https://codeload.github.com/libjpeg-turbo/libjpeg-turbo/tar.gz/refs/tags/3.2.2 -o .npu/jpeg.tar.gz
python3 tools/build_jpeg.py .npu/jpeg.tar.gz

# 2. 导出默认 4 款模型至 app/src/npu/assets/
uv run --torch-backend cpu tools/export_npu.py                  # head_s.onnx + head_l_960.onnx
uv run --torch-backend cpu tools/export_edgetam.py              # edgetam_* (1024) + edgetam_prompt.onnx
uv run --torch-backend cpu tools/export_edgetam_rect.py         # edgetam768_* (768)
uv run --torch-backend cpu tools/compact_edgetam.py             # edgetam768fast_mem_attn.onnx

# （可选）如需启用 YOLOE 自由词，再导出至 app/src/yoloe/assets/
# uv run --torch-backend cpu tools/export_yoloe.py

# 3. 运行单测并打包精简 NPU 版 APK（默认不打 YOLOE；需 YOLOE 加 -Pyoloe=true）
./gradlew -Pnpu=true testDebugUnitTest assembleDebug
```

> 去掉 `-Pnpu=true` 即构建不含 QNN 与模型的普通导图/遥控版 APK。分发前请自行核对 Ultralytics、Meta EdgeTAM 与 Qualcomm QNN 运行库的对应许可协议。
