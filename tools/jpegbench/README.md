# A1 USB 取景 JPEG 对照实验

仅供 OPD2413 的 NPU 调试包使用。按 NPU.md 准备本地 SDK、模型与 libjpeg-turbo。从仓库根目录运行 `./tools/jpegbench/build.ps1`，产物为 `.npu/planes/bench.apk`，使用 .lab 包名。打开取景页，保持 AI 关闭、1× 预览，约一分钟后读取 logcat 的 PlaneTrial 标签。测试完成后恢复常规调试包。常规构建不包含测试钩子。

每三张解码输入抽一张，使用同一帧交替测试先后顺序。计时单位为毫秒，日志给出 P50/P95。取景线程还会执行正常解码，实验期间的页面总耗时包含额外工作。

* Bitmap 组先预热 12 对，再测试 120 对。比较 Android BitmapFactory 默认新分配与 inBitmap 复用。用 sameAs 核对像素。复用对象仅由测试线程访问，不交给 UI 或推理线程。
* 平面组预热 32 对，全分辨率和半分辨率各测 180 对。两条路径都使用 libjpeg-turbo 和预分配输出，计时含创建与销毁解码器，不含 JNI 获取压缩数据和分配输出。RGBA 输出 4 字节每像素，原始 YCbCr 4:2:2 共 2 字节每像素。
* 半分辨率从 512×340 中心裁出 480×320，比较 RGBA 去除 alpha 和 4:2:2 插值转 RGB。different 为累计不一致字节数，max 为最大绝对差。total 为每张图解码与转换之和的分位数。没有执行 NPU 推理、纹理上传或 GPU 显示。

实测记录见 NPU.md。相机画面复杂度、设备温度与调度均会影响耗时。
