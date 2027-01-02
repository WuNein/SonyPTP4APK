# MyA1
[骁龙 NPU 版 · EdgeTAM 768×512 五槽、YOLO26l 和 YOLO26s](NPU.md) · [1.2.1 发布说明](release/v1.2.1/ReleaseNotes.md)

纯原生 Java 17 + **Material Design 3** (Dynamic Color) 安卓工具，专为 **Sony A1 (`ILCE-1`)** 等索尼微单打造：通过 USB-C 直连实现 **10-bit HEIF (`.HIF` → `.heif`) / RAW (`.ARW`) / 视频高速无损导图** 与 **PC Remote 全屏实时取景遥控**。

> **零登录 · 零账号 · 零云盘 · 无网络权限**：`AndroidManifest.xml` 不声明 `INTERNET` 与 `CAMERA` 权限，纯离线本地运行。

---

## 核心特性

### 1. 高速双模 USB 连接（PC Remote + MTP）
- **优先 Sony PC Remote (`RemoteTransfer 0x923B–0x923E`)**：
  - 双卡槽分页非阻塞扫描，**1,343 张照片实测仅需 ~0.6 秒**（传统 MTP 约 56 秒），且不锁相机快门。
  - **USB 3.2 流水线 DMA 传输**：`16 MiB` 分块 + `4 × 256 KiB` 异步 `UsbRequest` 流水线直写 `MediaStore`，在 Sony A1 + OnePlus 13 上实测持续写入速度 **160–177 MB/s**。
  - 遇到安卓异步 `UsbRequest` 异常时自动降级并锁定同步 `bulkTransfer`，避免卡死。
- **物理拔线即刻软释放 & 智能等待模式切换**：
  - `Application` 全局监听 `ACTION_USB_DEVICE_DETACHED`，拔线毫秒级释放接口句柄并终止挂起传输；
  - 禁止向 Sony 机身发送破坏性的 `PTP_USB_REQUEST_RESET (0x66)`；
  - 插线检测到模式选择菜单（`0x096F`）时自动耐心等待并巡检重连。
- **同时兼容标准 USB MTP 模式**（`GetPartialObject 0x101B` 分块流式读取 + `GetObject` 回退）。

### 2. 10-bit HEIF (`.HIF`) / RAW / 视频无损导图与看图
- **原片零重编码直写**：完整识别 Sony `.HIF`（兼容 `0x3812`/`0x3800` 及厂商格式码），导出至 `Pictures/MyA1` 时自动规范为 `.heif` (`image/heif`)，100% 保留 10-bit 4:2:0 / 4:2:2 色彩与 EXIF；视频导出至 `Movies/MyA1` 并支持直接唤起系统播放器。
- **两阶段渐进式 50MP HEIF 看图**：
  - Stage 0：秒开本地缩略图；
  - Stage 1：约 20ms 解码 Sony 内嵌 `1616×1080` (`heix`) 屏显图（自动裁除 4:3 缩略图黑边）；
  - Stage 2：后台流式拉取原片并用 Android 10+ 硬件 GPU `ImageDecoder`（宽色域 + 整数降采样）无卡顿升级高清图；遇手机硬解不支持的 4:2:2 HEIF 优雅保留预览并支持一键无损导出。
- **高帧率照片墙**：RAW+HEIF 共享缩略图去重、48 MiB 缩略图 + 160 MiB 预览图有界 LRU 磁盘缓存、LIFO 离屏自动取消队列。

### 3. 全屏实时取景、遥控拍摄与可选 USB Turbo 加速（Sony PC Remote）
- 支持 Sony A1 原生 `1024×680` Live View 实时监看、1×/2× 对焦放大、横竖屏切换。
- 实时读取与修改 **快门 / 光圈 / ISO / 曝光补偿 / 对焦模式 / 对焦区域**，以及电量与录像状态显示。
- 支持 **点按对焦与区域对焦**：
  - 点对焦（Spot S/M/L / 扩展点）通过 `0x9207 / 0xD2DC` 直接移动对焦框；
  - 区域 / 广域 / 跟踪模式通过 `0x9207 / 0xD2E4` 触发触屏对焦与原厂跟踪，并提供一键 **`↺ 对焦回中`**（`0xD2E5`）。
- 支持半按对焦 (`AF-ON`)、快门释放 (`S1+S2`) 与视频录启停 (`REC`)，拍摄返回照片墙自动刷新。
- **可选 Sony A1 USB Turbo AF 桥接（`0x92F0 / 0x92F1`）**：配合开启了 `USB高速跟焦` 的 `Sony-A1-Plugin` 相机插件时自动启用，零回退影响原厂机身：
  - `0x92F0` 直读相机 `H_MONI` `640×426` UYVY（`600 KiB` 单 URB + NEON 硬件色彩转换，实测 **77–90 fps**，端到端解码与传输大幅提速）；
  - 通过 `0x92F0` 顺路夹带与 `0x92F1` 异步直写 CP `H8/H9/H10`，在 **跟踪: 广域** 下点击目标可先以 `0xD2E4` 拉起原厂 120 Hz 跟踪框，再由手机 NPU 实时纠偏并在漂移/丢失时重锚定。

### 4. Material 3 横竖屏自适应界面
- **横屏沉浸式宽屏布局**：自动隐藏状态栏并延伸至挖孔全面屏边缘，左侧 `NavigationRailView` + 快捷工具轨、右侧竖排格式筛选与多选轨，中间 5 列照片墙与 3:2 大图预览享有 **100% 纵向可视空间**。
- **竖屏简洁布局**：顶栏合并显示机型、双卡槽与传输模式，去冗余卡片，支持多选、仅选 HEIF、一键批量导出与内置 USB 诊断日志弹窗。

---

## 相机端推荐设置（Sony A1）

1. 相机菜单 → **设置（黄色工具箱）** → **USB** → **USB 连接模式** → 选择 **「电脑遥控 (PC Remote)」**（强烈建议直接设为默认，而非「连接时选择」，可避免系统 USB 休眠导致切换超时，插线 0.5 秒直连）。
2. 用支持 USB 3.2 的 Type-C 数据线直连手机与相机即可同时使用高速导图与遥控取景。

---

## 构建与测试

环境要求：**JDK 17**、**Android SDK 35**（`build-tools;35.0.0`、`platforms;android-35`）。

可选加速：在 Android SDK 中安装 `ndk;27.3.13750724` 后，构建会自动包含 ARM64 NEON 转换库。该 APK 适用于 ARM64 手机。Android 13 及以上的兼容设备可直接将全范围 BT.709 的 10 位像素写入 P010 编码缓冲区。诊断日志中的 `NEON 204/204` 表示该照片所有分块均已加速。缺少该版本 NDK 时仍可构建纯 Java 版本。

在支持 P010 的高通手机上，未旋转的 Sony A1 8640×5760、3×3 分块、全范围 SDR HEIF 可使用 HEVC 硬件解码。诊断日志中的 `config=P010` 表示已启用，随后由 NEON 处理颜色并送入 HEVC 编码器。其他布局、色彩配置或硬解失败时沿用系统图片解码。

```bash
# 编译 Debug APK
./gradlew assembleDebug

# 运行全部 JVM 单元测试
./gradlew testDebugUnitTest
```

Windows PowerShell 也提供了快捷脚本 `build.ps1`（自动兼容本地 `.toolchains` 或系统环境变量）：

```powershell
.\build.ps1 build    # 编译 Debug APK
.\build.ps1 test     # 运行单元测试
.\build.ps1 install  # 编译并通过 ADB 安装启动
.\build.ps1 logs     # 查看 MyA1 诊断日志
```

---

## 项目结构

```text
app/src/main/java/com/mya1/transfer/
├── MyA1Application.java          # 全局单例与 USB 物理拔线监听
├── ptp/
│   ├── PtpTransport.java         # USB Host PTP/MTP + Sony SDIO/RemoteTransfer + Turbo URB 引擎
│   ├── SonyRemoteProtocol.java   # 0x1001 DeviceInfo 与 0x923B/0x923C 编解码
│   ├── SonyRemoteControl.java    # Live View (0xFFFFC002) 与 0x9209/0x9205/0x9207 控制编解码
│   ├── TurboBridgeProtocol.java  # 可选 0x92F0/0x92F1 相机侧高速取景与 AF 提议协议
│   ├── TurboYuv.java             # NEON UYVY -> ARGB_8888 转换桥接
│   ├── SonyCameraProfiles.java   # Sony 机身 VID/PID 识别配置
│   ├── CameraStorageParser.java  # MTP 对象解析与 .HIF/RAW+HEIF 配对
│   ├── CameraItem.java           # 照片/视频/卡槽数据模型
│   └── DiagnosticLog.java        # 线程安全环形诊断日志
├── cache/
│   ├── BoundedDiskCache.java     # 有界 LRU 磁盘缓存
│   └── ThumbnailLoader.java      # 三级缓存 + LIFO 离屏取消缩略图加载器
├── export/
│   ├── MediaStoreExporter.java   # 零拷贝 MediaStore 无损流式导出
│   └── ImportedGalleryRepository.java
└── ui/
    ├── MainActivity.java         # 竖屏 / 横屏全高自适应导图主界面
    ├── PhotoViewerActivity.java  # 两阶段 10-bit HEIF 渐进式大图预览
    ├── RemoteLiveViewActivity.java # 全屏横屏遥控取景与点按对焦
    ├── CameraGridAdapter.java / ImportedGridAdapter.java
    ├── ZoomImageView.java / FocusReticleView.java
    └── DiagnosticsBottomSheet.java
```

---

## 许可协议与致谢

本项目采用 **[MIT + No Capture License (MITNC-1.1)](LICENSE)**（`LicenseRef-MITNC-1.1`，Source-Available 协议）发布，详见 [LICENSE](LICENSE)。

- USB/PTP 主机传输与存储解析机制借鉴改造自 MIT 协议项目 [Tauber01/ZENCHE](https://github.com/Tauber01/ZENCHE)（原版 MIT 版权与许可声明保留在 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)）。
- 其余 Sony PC Remote 协议编解码、磁盘缓存、LIFO 调度及 Material 3 界面均为独立原生 Java 实现，不含任何 GPL 代码。
