# MyA1 v1.2.0 · 端侧 AI 追踪跟焦与 Sony A1 USB Turbo 加速

本次发布同时提供 **普通版**（约 5 MB，纯导图 + 遥控取景）与 **骁龙 NPU 精简版**（约 134 MB，支持骁龙 8 Elite / 8 Elite Gen 5，包名 `com.mya1.transfer.npu`，可与普通版共存）。

## 本次更新

- **端侧 NPU 实时追踪与跟焦（NPU 版）**：
  - 集成 **EdgeTAM（768 快速 3 槽 / 1024 高精度）+ SAMURAI / DAM 双记忆库** 任意物体点击分割追踪，支持遮挡冻结记忆与重现自动重锁。
  - 集成 **YOLO26l（960×640 混合 INT8，默认）** 与 **YOLO26s（640×448 极低延迟）**，配合 HSV + 空间梯度外观 **Re-ID** 与四档卡尔曼/运动预测跟焦速度（柔和 / 均衡 / 灵敏 / 极速 `SportAim`）。
  - 精简无用 W8A16 与旧模型并剥离离线推理无需用到的 `libQnnHtpPrepare.so`，不锁机型/SoC，同时内置 **HTP v79（8 Elite）与 v81（8 Elite Gen 5）** 运行库。
  - 源码保留可选 **YOLOE-26l** 自由词开放检测（默认不打包以缩减体积，源码编译加 `-Pyoloe=true` 可开启）。
- **Sony A1 USB Turbo AF 桥接（`0x92F0 / 0x92F1`，可选加速）**：
  - 配合开启「设置 → 扩展设置 → USB高速跟焦」的 `Sony-A1-Plugin` 相机插件时自动启用：`600 KiB` 单 URB 直读 `H_MONI` `640×426` UYVY + NEON 色彩转换，实测 **77–90 fps**，AF 顺路夹带发令到确认中位数约 **1.0 ms**。
  - **跟踪: 广域** 模式下点击目标先以 `0xD2E4` 拉起原厂 120 Hz 跟踪框，再由手机 NPU 协同微调与 `H10` 漂移/失锁重锚定。
  - 未安装或未开启相机插件时无感回退标准 Sony PC Remote 协议。
- **取景与传输链路优化**：
  - 复用 `UsbRequest` 减少高频取景 JNI 开销，优化对焦指令优先调度与 JPEG 解码缓冲复用。

## 安装与兼容性

- **普通版 `MyA1-v1.2.0-release.apk`**：适用于 Android 8.0+ ARM64 手机，已安装 v1.1.0 正式版的用户可直接覆盖升级。
- **NPU 版 `MyA1-v1.2.0-npu-release.apk`**：适用于 Android 12+ 骁龙 8 Elite / 8 Elite Gen 5 ARM64 设备（不锁机型）。
- 两个版本均**不申请任何网络权限**，纯离线运行。校验码见 `SHA256SUMS.txt`。
