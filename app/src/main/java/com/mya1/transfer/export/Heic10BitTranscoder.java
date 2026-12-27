package com.mya1.transfer.export;

import android.graphics.Bitmap;
import android.graphics.BitmapShader;
import android.graphics.Canvas;
import android.graphics.Paint;
import android.graphics.Shader;
import android.os.SystemClock;
import android.graphics.ColorSpace;
import android.graphics.ImageDecoder;
import android.media.Image;
import android.media.MediaCodec;
import android.media.MediaCodecInfo;
import android.media.MediaCodecList;
import android.media.MediaFormat;
import android.media.MediaMuxer;
import android.os.Build;

import com.mya1.transfer.ptp.DiagnosticLog;

import java.io.File;
import java.io.FileDescriptor;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Hardware-accelerated 10-bit HEIC re-tiler for Sony A1 50MP .HIF files.
 *
 * Why this exists:
 * - Sony A1 .HIF uses 10-bit HEVC Main 10 (ftyp=heix) with 3x3 huge 2880x1920 tiles.
 * - OEM Android galleries (e.g. ColorOS / OxygenOS) fail to region-decode 2880x1920 heix tiles,
 *   forcing pinch-zoom to stretch the blurry 1616x1080 embedded screennail.
 * - Re-tiling at full 50MP resolution into standard 512x512 Android HEIC grid tiles via
 *   hardware MediaCodec (HEVCProfileMain10 + COLOR_FormatYUVP010) and MediaMuxer (MUXER_OUTPUT_HEIF)
 *   preserves 10-bit depth, full 50MP sharpness, color metadata, and Sony EXIF while unlocking
 *   razor-sharp 1:1 pinch-zoom in system galleries!
 */
public final class Heic10BitTranscoder {
    public static final int TILE_SIZE = 512;
    private static final int DEFAULT_QUALITY = 90;
    private static final int FALLBACK_VBR_BITRATE = 12_000_000;
    private static final int BUFFER_FLAG_MUXER_DATA = 16; // AOSP MediaCodec.BUFFER_FLAG_MUXER_DATA
    private static final int COLOR_FORMAT_YUV_P010 = 0x36; // API 33 MediaCodecInfo.CodecCapabilities.COLOR_FormatYUVP010

    public interface ProgressCallback {
        // (0, 0) signals source decoding before tile dimensions are known.
        void onProgress(int completedTiles, int totalTiles);
    }

    public static final class NclxColorInfo {
        public final int primaries;
        public final int transfer;
        public final int matrix;
        public final boolean fullRange;

        public NclxColorInfo(int primaries, int transfer, int matrix, boolean fullRange) {
            this.primaries = primaries;
            this.transfer = transfer;
            this.matrix = matrix;
            this.fullRange = fullRange;
        }

        public boolean isBt2020() {
            return primaries == 9;
        }

        public int toAndroidColorStandard() {
            if (primaries == 9) return MediaFormat.COLOR_STANDARD_BT2020;
            return MediaFormat.COLOR_STANDARD_BT709;
        }

        public int toAndroidColorTransfer() {
            if (transfer == 18) return MediaFormat.COLOR_TRANSFER_HLG;
            if (transfer == 16) return MediaFormat.COLOR_TRANSFER_ST2084;
            return MediaFormat.COLOR_TRANSFER_SDR_VIDEO;
        }

        public int toAndroidColorRange() {
            return fullRange ? MediaFormat.COLOR_RANGE_FULL : MediaFormat.COLOR_RANGE_LIMITED;
        }
    }

    public static final class TranscodeResult {
        public final int width;
        public final int height;
        public final boolean is10Bit;
        public final int tileCount;
        public final long elapsedMs;

        public TranscodeResult(int width, int height, boolean is10Bit, int tileCount, long elapsedMs) {
            this.width = width;
            this.height = height;
            this.is10Bit = is10Bit;
            this.tileCount = tileCount;
            this.elapsedMs = elapsedMs;
        }
    }

    // Precomputed IEEE-754 float16 -> 10-bit [0..1023] lookup tables (zero per-pixel float math!)
    private static final short[] HALF_TO_10BIT_GAMMA = buildHalfTo10BitLut(false);
    private static final short[] HALF_TO_10BIT_LINEAR_TO_SRGB = buildHalfTo10BitLut(true);

    private Heic10BitTranscoder() {
    }

    /**
     * Converts a Sony .HIF/.heif file into a standard 512x512 tiled 10-bit HEIC written to outFd.
     */
    static final class Prepared implements AutoCloseable {
        final Bitmap bitmap;
        final ByteBuffer grid;
        final NclxColorInfo color;
        final byte[] exif;
        final long decodeMs;

        Prepared(Bitmap bitmap, ByteBuffer grid, NclxColorInfo color, byte[] exif, long decodeMs) {
            this.bitmap = bitmap;
            this.grid = grid;
            this.color = color;
            this.exif = exif;
            this.decodeMs = decodeMs;
        }

        @Override public void close() {
            if (bitmap != null) bitmap.recycle();
            if (grid != null) android.os.SharedMemory.unmap(grid);
        }
    }

    static Prepared prepare(File sourceHeif, ProgressCallback progress) throws IOException {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.P) {
            throw new IOException("系统版本过低（需 Android 9+ 才支持 HEIC 硬件封装）");
        }
        long startMs = SystemClock.elapsedRealtime();

        if (progress != null) progress.onProgress(0, 0);
        // 1. Read original color metadata (nclx) & raw ISOBMFF Exif item from Sony .HIF
        byte[] headerProbe = readHeadBytes(sourceHeif, 32 * 1024);
        NclxColorInfo nclx = parseNclx(headerProbe);
        byte[] isoExifItem = extractIsoExifPayload(sourceHeif);

        if (NATIVE_P010 && nclx != null && nclx.fullRange && nclx.primaries == 1
                && nclx.transfer == 13 && nclx.matrix == 5 && findHardwareHevc10BitEncoderName() != null) {
            long[][] tiles = SonyGridDecoder.grid(headerProbe, sourceHeif.length());
            if (tiles != null) {
                ByteBuffer decoded = SonyGridDecoder.decode(sourceHeif, tiles);
                if (decoded != null) return new Prepared(null, decoded, nclx, isoExifItem,
                        SystemClock.elapsedRealtime() - startMs);
            }
        }

        // 2. Decode full-resolution 50MP bitmap preserving 10-bit+ precision (RGBA_F16 / RGBA_1010102)
        ImageDecoder.Source src = ImageDecoder.createSource(sourceHeif);
        Bitmap bitmap = ImageDecoder.decodeBitmap(src, (decoder, info, s) -> {
            decoder.setAllocator(ImageDecoder.ALLOCATOR_SOFTWARE);
            decoder.setMemorySizePolicy(ImageDecoder.MEMORY_POLICY_DEFAULT);
        });
        if (bitmap == null) {
            throw new IOException("无法解码源 HEIF 文件");
        }

        return new Prepared(bitmap, null, nclx, isoExifItem, SystemClock.elapsedRealtime() - startMs);
    }

    static TranscodeResult encode(Prepared source, FileDescriptor outFd, DiagnosticLog log,
                                  ProgressCallback progress, AtomicBoolean cancelled) throws Exception {
        long decodeMs = source.decodeMs;
        long startMs = SystemClock.elapsedRealtime() - decodeMs;
        Bitmap bitmap = source.bitmap;
        NclxColorInfo nclx = source.color;
        byte[] isoExifItem = source.exif;
        int width = bitmap == null ? SonyGridDecoder.WIDTH : bitmap.getWidth();
        int height = bitmap == null ? SonyGridDecoder.HEIGHT : bitmap.getHeight();
        ColorSpace cs = bitmap == null ? null : bitmap.getColorSpace();
        boolean isLinearCs = (cs != null && cs.getName() != null
                && cs.getName().toLowerCase(Locale.US).contains("linear"));

        // Refine color info from decoded ColorSpace if nclx was absent
        if (nclx == null) {
            nclx = inferColorFromColorSpace(cs);
        }

        if (log != null) {
            log.info("heic10", String.format(
                    Locale.US,
                    "开始 512 分块重编码：%dx%d config=%s cs=%s nclx=(%d/%d/%d,full=%s) exif=%dB",
                    width, height,
                    bitmap == null ? "P010" : bitmap.getConfig(),
                    cs != null ? cs.getName() : "default",
                    nclx.primaries, nclx.transfer, nclx.matrix, nclx.fullRange,
                    isoExifItem != null ? isoExifItem.length : 0));
        }

        int gridCols = (width + TILE_SIZE - 1) / TILE_SIZE;
        int gridRows = (height + TILE_SIZE - 1) / TILE_SIZE;
        int totalTiles = gridRows * gridCols;
        if (progress != null) progress.onProgress(0, totalTiles);

        // 3. Configure hardware HEVC Main10 (10-bit P010) encoder, fallback to 8-bit if unsupported
        EncoderSession session = openBestHevcTileEncoder(nclx, log);
        MediaCodec codec = session.codec;
        boolean is10Bit = session.is10Bit;
        MediaMuxer muxer = null;
        boolean useNative = NATIVE_P010 && is10Bit && nclx.fullRange && !nclx.isBt2020()
                && (bitmap == null || bitmap.getConfig() == Bitmap.Config.RGBA_1010102);
        int parallelism = Math.min(useNative && source.grid == null ? 2 : 4, Runtime.getRuntime().availableProcessors());
        TileSlot[] slots = new TileSlot[parallelism];
        ExecutorService workers = Executors.newFixedThreadPool(parallelism);

        try {
            muxer = new MediaMuxer(outFd, MediaMuxer.OutputFormat.MUXER_OUTPUT_HEIF);
            int trackIndex = -1;
            boolean muxerStarted = false;

            if (log != null) log.info("heic10", "编码器 " + codec.getName() + "，并行分块 " + slots.length);
            for (int i = 0; i < slots.length; i++) {
                slots[i] = new TileSlot(bitmap, source.grid, nclx, is10Bit, isLinearCs);
            }
            int scheduled = 0;
            long lastProgress = SystemClock.elapsedRealtime();
            long prepareMs = lastProgress - startMs;
            long convertNs = 0;
            MediaCodec.BufferInfo outInfo = new MediaCodec.BufferInfo();
            int submittedTiles = 0;
            int writtenTiles = 0;
            boolean eosSubmitted = false;

            while (writtenTiles < totalTiles) {
                if (cancelled != null && cancelled.get()) {
                    throw new IOException("已取消转码");
                }

                if (SystemClock.elapsedRealtime() - lastProgress > 15000) {
                    throw new IOException("HEVC 编码超时，已输出 " + writtenTiles + "/" + totalTiles);
                }
                boolean fed = false;
                // Only the coordinator touches MediaCodec. Workers write disjoint inputs.
                while (scheduled < totalTiles && scheduled - submittedTiles < slots.length) {
                    int inIdx = codec.dequeueInputBuffer(0);
                    if (inIdx < 0) break;
                    int index = scheduled++;
                    TileSlot slot = slots[index % slots.length];
                    slot.inputIndex = inIdx;
                    ByteBuffer buffer = codec.getInputBuffer(inIdx);
                    if (buffer == null) throw new IOException("无法读取编码器输入缓冲");
                    slot.size = buffer.capacity();
                    Image image = codec.getInputImage(inIdx);
                    if (image == null) throw new IOException("编码器未提供 InputImage");
                    slot.ready = workers.submit(() -> {
                        slot.fill(image, index, gridCols);
                        return null;
                    });
                }
                // HEIF grids must be submitted in row-major order, even if tasks finish out of order.
                if (submittedTiles < scheduled) {
                    TileSlot slot = slots[submittedTiles % slots.length];
                    long begin = System.nanoTime();
                    slot.ready.get(15, TimeUnit.SECONDS);
                    convertNs += System.nanoTime() - begin;
                    codec.queueInputBuffer(slot.inputIndex, 0, slot.size, submittedTiles * 33_333L, 0);
                    submittedTiles++;
                    fed = true;
                } else if (submittedTiles == totalTiles && !eosSubmitted) {
                    int inIdx = codec.dequeueInputBuffer(0);
                    if (inIdx >= 0) {
                        codec.queueInputBuffer(inIdx, 0, 0, submittedTiles * 33_333L,
                                MediaCodec.BUFFER_FLAG_END_OF_STREAM);
                        eosSubmitted = true;
                    }
                }

                // Drain encoded HEVC tiles -> MediaMuxer HEIF container
                int outIdx = codec.dequeueOutputBuffer(outInfo, fed ? 0 : 1_000);
                if (outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                    MediaFormat outFmt = codec.getOutputFormat();
                    outFmt.setString(MediaFormat.KEY_MIME, MediaFormat.MIMETYPE_IMAGE_ANDROID_HEIC);
                    outFmt.setInteger(MediaFormat.KEY_WIDTH, width);
                    outFmt.setInteger(MediaFormat.KEY_HEIGHT, height);
                    outFmt.setInteger(MediaFormat.KEY_TILE_WIDTH, TILE_SIZE);
                    outFmt.setInteger(MediaFormat.KEY_TILE_HEIGHT, TILE_SIZE);
                    outFmt.setInteger(MediaFormat.KEY_GRID_ROWS, gridRows);
                    outFmt.setInteger(MediaFormat.KEY_GRID_COLUMNS, gridCols);
                    outFmt.setInteger(MediaFormat.KEY_IS_DEFAULT, 1);
                    outFmt.setInteger(MediaFormat.KEY_COLOR_STANDARD, nclx.toAndroidColorStandard());
                    outFmt.setInteger(MediaFormat.KEY_COLOR_TRANSFER, nclx.toAndroidColorTransfer());
                    outFmt.setInteger(MediaFormat.KEY_COLOR_RANGE, nclx.toAndroidColorRange());
                    trackIndex = muxer.addTrack(outFmt);
                    muxer.start();
                    muxerStarted = true;
                } else if (outIdx >= 0) {
                    ByteBuffer outBuf = codec.getOutputBuffer(outIdx);
                    if (outBuf != null
                            && outInfo.size > 0
                            && (outInfo.flags & MediaCodec.BUFFER_FLAG_CODEC_CONFIG) == 0
                            && muxerStarted) {
                        outBuf.position(outInfo.offset);
                        outBuf.limit(outInfo.offset + outInfo.size);
                        muxer.writeSampleData(trackIndex, outBuf, outInfo);
                        writtenTiles++;
                        lastProgress = SystemClock.elapsedRealtime();
                        if (progress != null) {
                            progress.onProgress(writtenTiles, totalTiles);
                        }
                    }
                    boolean eos = (outInfo.flags & MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0;
                    codec.releaseOutputBuffer(outIdx, false);
                    if (eos) break;
                }
            }

            if (writtenTiles != totalTiles) throw new IOException("HEIC 分块不完整");
            int nativeTiles = 0;
            for (TileSlot slot : slots) nativeTiles += slot.nativeTiles;
            if (log != null) log.info("heic10", "NEON " + nativeTiles + "/" + totalTiles + "，读取及解码 " + decodeMs + "ms，编码器准备 " + (prepareMs - decodeMs)
                    + "ms，等待分块转换 " + convertNs / 1000000 + "ms");
            // 4. Embed original Sony EXIF item directly into HEIC container via BUFFER_FLAG_MUXER_DATA
            if (muxerStarted && trackIndex >= 0 && isoExifItem != null && isoExifItem.length > 8) {
                try {
                    ByteBuffer exifPayload = muxerExif(isoExifItem);
                    MediaCodec.BufferInfo exifInfo = new MediaCodec.BufferInfo();
                    exifInfo.offset = 0;
                    exifInfo.size = exifPayload.remaining();
                    exifInfo.presentationTimeUs = 0;
                    exifInfo.flags = BUFFER_FLAG_MUXER_DATA;
                    muxer.writeSampleData(trackIndex, exifPayload, exifInfo);
                } catch (Exception exifErr) {
                    if (log != null) {
                        log.warn("heic10", "写入 EXIF 块被跳过：" + exifErr.getMessage());
                    }
                }
            }

            if (muxerStarted) {
                muxer.stop();
            }
            long elapsed = SystemClock.elapsedRealtime() - startMs;
            if (log != null) {
                log.info("heic10", String.format(
                        Locale.US,
                        "10-bit HEIC 转码完成：%dx%d (%s, %d 块 512x512, 耗时 %.2fs)",
                        width, height,
                        is10Bit ? "10-bit Main10" : "8-bit Main",
                        writtenTiles,
                        elapsed / 1000.0));
            }
            return new TranscodeResult(width, height, is10Bit, writtenTiles, elapsed);
        } finally {
            // Never release codec memory while a cancelled tile is still writing to it.
            workers.shutdownNow();
            boolean interrupted = false;
            while (!workers.isTerminated()) {
                try {
                    workers.awaitTermination(1, TimeUnit.SECONDS);
                } catch (InterruptedException e) {
                    interrupted = true;
                }
            }
            if (interrupted) Thread.currentThread().interrupt();
            for (TileSlot slot : slots) {
                if (slot != null && slot.tile != null) slot.tile.recycle();
            }
            try {
                codec.stop();
            } catch (Exception ignored) {
            }
            try {
                codec.release();
            } catch (Exception ignored) {
            }
            if (muxer != null) {
                try {
                    muxer.release();
                } catch (Exception ignored) {
                }
            }
        }
    }

    private static final boolean NATIVE_P010 = loadP010();

    private static boolean loadP010() {
        if (Build.VERSION.SDK_INT < 33) return false;
        try {
            System.loadLibrary("mya1p010");
            return true;
        } catch (UnsatisfiedLinkError unavailable) {
            return false;
        }
    }

    private static native boolean convertP010(Bitmap bitmap, ByteBuffer grid, int x, int y, ByteBuffer luma,
            ByteBuffer u, ByteBuffer v, int yStride, int uvStride);

    private static boolean tryNative(Bitmap bitmap, ByteBuffer grid, int x, int y, Image input) {
        if (input.getFormat() != android.graphics.ImageFormat.YCBCR_P010) return false;
        Image.Plane[] planes = input.getPlanes();
        if (planes.length != 3 || planes[0].getPixelStride() != 2 ||
                planes[1].getPixelStride() != 4 || planes[2].getPixelStride() != 4 ||
                planes[1].getRowStride() != planes[2].getRowStride()) return false;
        return convertP010(bitmap, grid, x, y, planes[0].getBuffer().slice(),
                planes[1].getBuffer().slice(), planes[2].getBuffer().slice(),
                planes[0].getRowStride(), planes[1].getRowStride());
    }

    // Each slot owns one scratch bitmap and one dequeued codec input until submission.
    private static final class TileSlot {
        final Bitmap bitmap;
        final ByteBuffer grid;
        final NclxColorInfo nclx;
        final boolean is10Bit;
        int inputIndex;
        int size;
        Future<?> ready;
        int nativeTiles;
        final boolean isF16;
        final boolean is1010102;
        short[] f16Tile;
        int[] intTile;
        ByteBuffer f16RowBuf;
        ByteBuffer raw1010102Buf;
        final short[] halfLut;
        Bitmap tile;
        Canvas canvas;
        Paint paint;

        TileSlot(Bitmap bitmap, ByteBuffer grid, NclxColorInfo nclx, boolean is10Bit, boolean isLinearCs) {
            this.bitmap = bitmap;
            this.grid = grid;
            this.nclx = nclx;
            this.is10Bit = is10Bit;
            Bitmap.Config cfg = bitmap == null ? Bitmap.Config.RGBA_1010102 : bitmap.getConfig();
            isF16 = (cfg == Bitmap.Config.RGBA_F16);
            is1010102 = (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU
                    && cfg == Bitmap.Config.RGBA_1010102);

            halfLut = isLinearCs ? HALF_TO_10BIT_LINEAR_TO_SRGB : HALF_TO_10BIT_GAMMA;
        }

        private void allocateScratch() {
            Bitmap.Config cfg = bitmap.getConfig();
            ColorSpace cs = bitmap.getColorSpace();
            f16Tile = isF16 ? new short[TILE_SIZE * TILE_SIZE * 4] : null;
            intTile = (!isF16) ? new int[TILE_SIZE * TILE_SIZE] : null;
            f16RowBuf = isF16
                    ? ByteBuffer.allocate(TILE_SIZE * TILE_SIZE * 8).order(ByteOrder.LITTLE_ENDIAN)
                    : null;
            raw1010102Buf = is1010102
                    ? ByteBuffer.allocate(TILE_SIZE * TILE_SIZE * 4).order(ByteOrder.LITTLE_ENDIAN)
                    : null;

            // Keep the source format. Cropping via createBitmap may convert RGB10 to ARGB8.
            tile = (isF16 || is1010102)
                    ? Bitmap.createBitmap(TILE_SIZE, TILE_SIZE, cfg, false, cs) : null;
            canvas = tile == null ? null : new Canvas(tile);
            paint = new Paint(0);
            if (tile != null) {
                paint.setShader(new BitmapShader(bitmap, Shader.TileMode.CLAMP, Shader.TileMode.CLAMP));
            }
        }

        void fill(Image inputImage, int index, int gridCols) throws IOException {
            int width = bitmap == null ? SonyGridDecoder.WIDTH : bitmap.getWidth();
            int height = bitmap == null ? SonyGridDecoder.HEIGHT : bitmap.getHeight();
            int row = index / gridCols;
            int col = index % gridCols;
            int srcX = col * TILE_SIZE;
            int srcY = row * TILE_SIZE;
            int copyW = Math.min(TILE_SIZE, width - srcX);
            int copyH = Math.min(TILE_SIZE, height - srcY);

            if (NATIVE_P010 && is1010102 && is10Bit && nclx.fullRange && !nclx.isBt2020()
                    && tryNative(bitmap, grid, srcX, srcY, inputImage)) {
                nativeTiles++;
                return;
            }
            if (grid != null) {
                // Flexible / planar codec inputs cannot be filled by the interleaved JNI writer.
                if (intTile == null) intTile = new int[TILE_SIZE * TILE_SIZE];
                SonyGridDecoder.unpack(grid, srcX, srcY, intTile);
                fillYuvFrom1010102Tile(inputImage, intTile, is10Bit, nclx);
                return;
            }
            if (paint == null) allocateScratch();
            if (canvas != null) {
                canvas.save();
                canvas.translate(-srcX, -srcY);
                canvas.drawRect(srcX, srcY, srcX + TILE_SIZE, srcY + TILE_SIZE, paint);
                canvas.restore();
                ByteBuffer raw = isF16 ? f16RowBuf : raw1010102Buf;
                raw.clear();
                tile.copyPixelsToBuffer(raw);
                raw.flip();
                if (isF16) raw.asShortBuffer().get(f16Tile);
                else raw.asIntBuffer().get(intTile);
            }
            if (isF16) {
                fillYuvFromF16Tile(inputImage, f16Tile, halfLut, is10Bit, nclx);
            } else if (is1010102) {
                fillYuvFrom1010102Tile(inputImage, intTile, is10Bit, nclx);
            } else {
                readIntTile(bitmap, srcX, srcY, copyW, copyH, intTile);
                fillYuvFromArgb8888Tile(inputImage, intTile, is10Bit, nclx);
            }

        }
    }

    private static final class EncoderSession {
        final MediaCodec codec;
        final boolean is10Bit;

        EncoderSession(MediaCodec codec, boolean is10Bit) {
            this.codec = codec;
            this.is10Bit = is10Bit;
        }
    }

    private static EncoderSession openBestHevcTileEncoder(
            NclxColorInfo nclx,
            DiagnosticLog log) throws IOException {
        boolean try10Bit = Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU;
        String hw10Name = try10Bit ? findHardwareHevc10BitEncoderName() : null;

        // Attempt 1: Hardware 10-bit HEVC Main10 + YUVP010 in CQ quality mode
        if (hw10Name != null) {
            MediaCodec c = tryConfigureHevc(hw10Name, true, true, nclx);
            if (c != null) return new EncoderSession(c, true);
            // Attempt 2: Hardware 10-bit HEVC Main10 + YUVP010 in high-bitrate VBR mode
            c = tryConfigureHevc(hw10Name, true, false, nclx);
            if (c != null) return new EncoderSession(c, true);
            if (log != null) {
                log.warn("heic10", "硬件 10-bit P010 配置失败，尝试 8-bit 硬件 HEVC 编码器");
            }
        }

        // Fallback: Standard 8-bit HEVC 512x512 tiles
        MediaCodec c = tryConfigureHevc(null, false, true, nclx);
        if (c != null) return new EncoderSession(c, false);
        c = tryConfigureHevc(null, false, false, nclx);
        if (c != null) return new EncoderSession(c, false);
        throw new IOException("当前设备不支持 HEVC 硬件编码器");
    }

    private static String findHardwareHevc10BitEncoderName() {
        MediaCodecList list = new MediaCodecList(MediaCodecList.REGULAR_CODECS);
        String fallbackHw = null;
        for (MediaCodecInfo info : list.getCodecInfos()) {
            if (!info.isEncoder()) continue;
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q && info.isSoftwareOnly()) continue;
            for (String type : info.getSupportedTypes()) {
                if (!MediaFormat.MIMETYPE_VIDEO_HEVC.equalsIgnoreCase(type)) continue;
                try {
                    MediaCodecInfo.CodecCapabilities caps = info.getCapabilitiesForType(type);
                    boolean hasMain10 = false;
                    for (MediaCodecInfo.CodecProfileLevel pl : caps.profileLevels) {
                        if (pl.profile == MediaCodecInfo.CodecProfileLevel.HEVCProfileMain10) {
                            hasMain10 = true;
                            break;
                        }
                    }
                    boolean hasP010 = false;
                    for (int cf : caps.colorFormats) {
                        if (cf == COLOR_FORMAT_YUV_P010) {
                            hasP010 = true;
                            break;
                        }
                    }
                    if (hasMain10 && hasP010) {
                        // Prefer hardware CQ encoder (e.g. c2.qti.hevc.encoder.cq) for optimal still-image size/quality
                        MediaCodecInfo.EncoderCapabilities encCaps = caps.getEncoderCapabilities();
                        if (encCaps != null && encCaps.isBitrateModeSupported(
                                MediaCodecInfo.EncoderCapabilities.BITRATE_MODE_CQ)) {
                            return info.getName();
                        }
                        if (fallbackHw == null) {
                            fallbackHw = info.getName();
                        }
                    }
                } catch (Exception ignored) {
                }
            }
        }
        return fallbackHw;
    }

    private static MediaCodec tryConfigureHevc(
            String codecName,
            boolean use10Bit,
            boolean useCqMode,
            NclxColorInfo nclx) {
        MediaCodec codec = null;
        try {
            codec = codecName != null
                    ? MediaCodec.createByCodecName(codecName)
                    : MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_HEVC);
            MediaFormat fmt = MediaFormat.createVideoFormat(
                    MediaFormat.MIMETYPE_VIDEO_HEVC, TILE_SIZE, TILE_SIZE);
            fmt.setInteger(MediaFormat.KEY_COLOR_FORMAT,
                    use10Bit ? COLOR_FORMAT_YUV_P010
                            : MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible);
            if (use10Bit) {
                fmt.setInteger(MediaFormat.KEY_PROFILE,
                        MediaCodecInfo.CodecProfileLevel.HEVCProfileMain10);
            }
            fmt.setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 0);
            fmt.setInteger(MediaFormat.KEY_FRAME_RATE, 30);
            fmt.setInteger(MediaFormat.KEY_COLOR_STANDARD, nclx.toAndroidColorStandard());
            fmt.setInteger(MediaFormat.KEY_COLOR_TRANSFER, nclx.toAndroidColorTransfer());
            fmt.setInteger(MediaFormat.KEY_COLOR_RANGE, nclx.toAndroidColorRange());

            if (useCqMode) {
                fmt.setInteger(MediaFormat.KEY_BITRATE_MODE,
                        MediaCodecInfo.EncoderCapabilities.BITRATE_MODE_CQ);
                fmt.setInteger(MediaFormat.KEY_QUALITY, DEFAULT_QUALITY);
            } else {
                fmt.setInteger(MediaFormat.KEY_BITRATE_MODE,
                        MediaCodecInfo.EncoderCapabilities.BITRATE_MODE_VBR);
                fmt.setInteger(MediaFormat.KEY_BIT_RATE, FALLBACK_VBR_BITRATE);
            }
            codec.configure(fmt, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE);
            codec.start();
            return codec;
        } catch (Exception err) {
            if (codec != null) {
                try {
                    codec.release();
                } catch (Exception ignored) {
                }
            }
            return null;
        }
    }

    static ByteBuffer planeView(ByteBuffer buffer, int stride, int step, int side,
                                boolean tenBit) throws IOException {
        int bytes = tenBit ? 2 : 1;
        int span = (side - 1) * step + bytes;
        if (step < bytes || stride < span || (long)(side-1)*stride + span > buffer.remaining()) {
            throw new IOException("HEVC 输入平面布局异常");
        }
        return buffer.slice().order(ByteOrder.LITTLE_ENDIAN);
    }

    private static void readIntTile(
            Bitmap src,
            int srcX,
            int srcY,
            int copyW,
            int copyH,
            int[] outTile) {
        src.getPixels(outTile, 0, TILE_SIZE, srcX, srcY, copyW, copyH);
        if (copyW < TILE_SIZE || copyH < TILE_SIZE) {
            for (int y = 0; y < TILE_SIZE; y++) {
                int sy = Math.min(y, copyH - 1);
                int rowOff = y * TILE_SIZE;
                if (y >= copyH) {
                    System.arraycopy(outTile, sy * TILE_SIZE, outTile, rowOff, copyW);
                }
                int edgePx = outTile[rowOff + copyW - 1];
                for (int x = copyW; x < TILE_SIZE; x++) {
                    outTile[rowOff + x] = edgePx;
                }
            }
        }
    }

    /**
     * Converts a 512x512 RGBA_F16 tile straight into 10-bit P010 (or 8-bit YUV420) MediaCodec Image.
     * Uses exact BT.709 / BT.2020 matrix coefficients and precomputed float16->10-bit LUT!
     */
    private static void fillYuvFromF16Tile(
            Image dstImage,
            short[] f16Tile,
            short[] halfLut,
            boolean is10Bit,
            NclxColorInfo nclx) throws IOException {
        Image.Plane[] planes = dstImage.getPlanes();
        if (planes.length != 3 || (is10Bit && dstImage.getFormat() != android.graphics.ImageFormat.YCBCR_P010)) {
            throw new IOException("编码器输入格式不匹配 " + dstImage.getFormat());
        }
        int yRowStride = planes[0].getRowStride();
        int yPixStride = planes[0].getPixelStride();
        int uRowStride = planes[1].getRowStride();
        int uPixStride = planes[1].getPixelStride();
        int vRowStride = planes[2].getRowStride();
        int vPixStride = planes[2].getPixelStride();

        ByteBuffer yBuf = planeView(planes[0].getBuffer(), yRowStride, yPixStride, TILE_SIZE, is10Bit);
        ByteBuffer uBuf = planeView(planes[1].getBuffer(), uRowStride, uPixStride, TILE_SIZE / 2, is10Bit);
        ByteBuffer vBuf = planeView(planes[2].getBuffer(), vRowStride, vPixStride, TILE_SIZE / 2, is10Bit);
        boolean bt2020 = nclx.isBt2020();
        boolean fullRange = nclx.fullRange;

        // Fixed-point (x 1024) matrix weights for BT.2020 or BT.709
        final int kr = bt2020 ? 269 : 218;  // 0.2627 vs 0.2126
        final int kg = bt2020 ? 694 : 732;  // 0.6780 vs 0.7152
        final int kb = bt2020 ? 61 : 74;    // 0.0593 vs 0.0722
        final int cbScale = bt2020 ? 544 : 552; // 0.5 / (1 - Kb) * 1024
        final int crScale = bt2020 ? 694 : 650; // 0.5 / (1 - Kr) * 1024

        for (int y = 0; y < TILE_SIZE; y++) {
            int yLineBase = y * yRowStride;
            int pxRow = y * TILE_SIZE * 4;
            boolean sampleChromaRow = (y & 1) == 0;
            int uvRow = y >> 1;
            int uLineBase = uvRow * uRowStride;
            int vLineBase = uvRow * vRowStride;

            for (int x = 0; x < TILE_SIZE; x++) {
                int idx = pxRow + (x << 2);
                int r10 = halfLut[f16Tile[idx] & 0xFFFF];
                int g10 = halfLut[f16Tile[idx + 1] & 0xFFFF];
                int b10 = halfLut[f16Tile[idx + 2] & 0xFFFF];

                int y10 = (kr * r10 + kg * g10 + kb * b10 + 512) >> 10;
                int yOut = fullRange ? clamp10(y10) : clamp10(((y10 * 876 + 512) >> 10) + 64);

                int yPos = yLineBase + x * yPixStride;
                if (is10Bit) {
                    int p010 = yOut << 6;
                    yBuf.putShort(yPos, (short) p010);
                } else {
                    yBuf.put(yPos, (byte) (yOut >> 2));
                }

                if (sampleChromaRow && (x & 1) == 0) {
                    // Average 2x2 block for crisp 4:2:0 chroma subsampling
                    int idxR = idx + 4;
                    int idxD = idx + TILE_SIZE * 4;
                    int idxDR = idxD + 4;
                    int rAvg = (r10 + halfLut[f16Tile[idxR] & 0xFFFF]
                            + halfLut[f16Tile[idxD] & 0xFFFF]
                            + halfLut[f16Tile[idxDR] & 0xFFFF] + 2) >> 2;
                    int gAvg = (g10 + halfLut[f16Tile[idxR + 1] & 0xFFFF]
                            + halfLut[f16Tile[idxD + 1] & 0xFFFF]
                            + halfLut[f16Tile[idxDR + 1] & 0xFFFF] + 2) >> 2;
                    int bAvg = (b10 + halfLut[f16Tile[idxR + 2] & 0xFFFF]
                            + halfLut[f16Tile[idxD + 2] & 0xFFFF]
                            + halfLut[f16Tile[idxDR + 2] & 0xFFFF] + 2) >> 2;

                    int yAvg = (kr * rAvg + kg * gAvg + kb * bAvg + 512) >> 10;
                    int cbDelta = ((bAvg - yAvg) * cbScale) >> 10;
                    int crDelta = ((rAvg - yAvg) * crScale) >> 10;
                    int uOut = fullRange
                            ? clamp10(cbDelta + 512)
                            : clamp10(((cbDelta * 896) >> 10) + 512);
                    int vOut = fullRange
                            ? clamp10(crDelta + 512)
                            : clamp10(((crDelta * 896) >> 10) + 512);

                    int uvCol = x >> 1;
                    int uPos = uLineBase + uvCol * uPixStride;
                    int vPos = vLineBase + uvCol * vPixStride;
                    if (is10Bit) {
                        int uP010 = uOut << 6;
                        int vP010 = vOut << 6;
                        uBuf.putShort(uPos, (short) uP010);
                        vBuf.putShort(vPos, (short) vP010);
                    } else {
                        uBuf.put(uPos, (byte) (uOut >> 2));
                        vBuf.put(vPos, (byte) (vOut >> 2));
                    }
                }
            }
        }
    }

    private static void fillYuvFrom1010102Tile(
            Image dstImage,
            int[] tile,
            boolean is10Bit,
            NclxColorInfo nclx) throws IOException {
        fillYuvFromPackedIntTile(dstImage, tile, true, is10Bit, nclx);
    }

    private static void fillYuvFromArgb8888Tile(
            Image dstImage,
            int[] tile,
            boolean is10Bit,
            NclxColorInfo nclx) throws IOException {
        fillYuvFromPackedIntTile(dstImage, tile, false, is10Bit, nclx);
    }

    private static void fillYuvFromPackedIntTile(
            Image dstImage,
            int[] tile,
            boolean is1010102,
            boolean is10Bit,
            NclxColorInfo nclx) throws IOException {
        Image.Plane[] planes = dstImage.getPlanes();
        if (planes.length != 3 || (is10Bit && dstImage.getFormat() != android.graphics.ImageFormat.YCBCR_P010)) {
            throw new IOException("编码器输入格式不匹配 " + dstImage.getFormat());
        }
        int yRowStride = planes[0].getRowStride();
        int yPixStride = planes[0].getPixelStride();
        int uRowStride = planes[1].getRowStride();
        int uPixStride = planes[1].getPixelStride();
        int vRowStride = planes[2].getRowStride();
        int vPixStride = planes[2].getPixelStride();

        ByteBuffer yBuf = planeView(planes[0].getBuffer(), yRowStride, yPixStride, TILE_SIZE, is10Bit);
        ByteBuffer uBuf = planeView(planes[1].getBuffer(), uRowStride, uPixStride, TILE_SIZE / 2, is10Bit);
        ByteBuffer vBuf = planeView(planes[2].getBuffer(), vRowStride, vPixStride, TILE_SIZE / 2, is10Bit);
        boolean bt2020 = nclx.isBt2020();
        boolean fullRange = nclx.fullRange;
        final int kr = bt2020 ? 269 : 218;
        final int kg = bt2020 ? 694 : 732;
        final int kb = bt2020 ? 61 : 74;
        final int cbScale = bt2020 ? 544 : 552;
        final int crScale = bt2020 ? 694 : 650;

        for (int y = 0; y < TILE_SIZE; y++) {
            int yLineBase = y * yRowStride;
            int rowOff = y * TILE_SIZE;
            boolean sampleChromaRow = (y & 1) == 0;
            int uvRow = y >> 1;
            int uLineBase = uvRow * uRowStride;
            int vLineBase = uvRow * vRowStride;

            for (int x = 0; x < TILE_SIZE; x++) {
                int px = tile[rowOff + x];
                int r10, g10, b10;
                if (is1010102) {
                    // Android RGBA_1010102 memory order: R=[9:0], G=[19:10], B=[29:20]
                    r10 = px & 0x3FF;
                    g10 = (px >>> 10) & 0x3FF;
                    b10 = (px >>> 20) & 0x3FF;
                } else {
                    r10 = ((px >>> 16) & 0xFF) << 2;
                    g10 = ((px >>> 8) & 0xFF) << 2;
                    b10 = (px & 0xFF) << 2;
                }

                int y10 = (kr * r10 + kg * g10 + kb * b10 + 512) >> 10;
                int yOut = fullRange ? clamp10(y10) : clamp10(((y10 * 876 + 512) >> 10) + 64);

                int yPos = yLineBase + x * yPixStride;
                if (is10Bit) {
                    int p010 = yOut << 6;
                    yBuf.putShort(yPos, (short) p010);
                } else {
                    yBuf.put(yPos, (byte) (yOut >> 2));
                }

                if (sampleChromaRow && (x & 1) == 0) {
                    int cbDelta = ((b10 - y10) * cbScale) >> 10;
                    int crDelta = ((r10 - y10) * crScale) >> 10;
                    int uOut = fullRange
                            ? clamp10(cbDelta + 512)
                            : clamp10(((cbDelta * 896) >> 10) + 512);
                    int vOut = fullRange
                            ? clamp10(crDelta + 512)
                            : clamp10(((crDelta * 896) >> 10) + 512);
                    int uvCol = x >> 1;
                    int uPos = uLineBase + uvCol * uPixStride;
                    int vPos = vLineBase + uvCol * vPixStride;
                    if (is10Bit) {
                        int uP010 = uOut << 6;
                        int vP010 = vOut << 6;
                        uBuf.putShort(uPos, (short) uP010);
                        vBuf.putShort(vPos, (short) vP010);
                    } else {
                        uBuf.put(uPos, (byte) (uOut >> 2));
                        vBuf.put(vPos, (byte) (vOut >> 2));
                    }
                }
            }
        }
    }

    private static int clamp10(int val) {
        if (val < 0) return 0;
        if (val > 1023) return 1023;
        return val;
    }

    /** Pure-Java IEEE-754 half-float (16-bit) -> 10-bit [0..1023] converter for unit testing & LUT. */
    public static int halfBitsTo10Bit(int halfBits, boolean linearToSrgb) {
        float f = halfBitsToFloat(halfBits);
        if (Float.isNaN(f) || f <= 0f) return 0;
        if (f >= 1f) return 1023;
        if (linearToSrgb) {
            f = (f <= 0.0031308f)
                    ? (12.92f * f)
                    : (1.055f * (float) Math.pow(f, 1.0 / 2.4) - 0.055f);
            if (f <= 0f) return 0;
            if (f >= 1f) return 1023;
        }
        return Math.round(f * 1023f);
    }

    private static float halfBitsToFloat(int h) {
        int s = (h >>> 15) & 0x1;
        int e = (h >>> 10) & 0x1F;
        int m = h & 0x3FF;
        if (e == 0) {
            if (m == 0) return s == 0 ? 0f : -0f;
            float val = (float) (m * Math.pow(2.0, -24.0));
            return s == 0 ? val : -val;
        }
        if (e == 31) {
            return m == 0 ? (s == 0 ? Float.POSITIVE_INFINITY : Float.NEGATIVE_INFINITY) : Float.NaN;
        }
        int fBits = (s << 31) | ((e + 112) << 23) | (m << 13);
        return Float.intBitsToFloat(fBits);
    }

    private static short[] buildHalfTo10BitLut(boolean linearToSrgb) {
        short[] lut = new short[65536];
        for (int i = 0; i < 65536; i++) {
            lut[i] = (short) halfBitsTo10Bit(i, linearToSrgb);
        }
        return lut;
    }

    /** Parses the ISOBMFF 'colr' ('nclx') box from a Sony .HIF header. */
    public static NclxColorInfo parseNclx(byte[] data) {
        if (data == null || data.length < 19) return null;
        for (int i = 0; i <= data.length - 15; i++) {
            if (data[i] == 'c' && data[i + 1] == 'o' && data[i + 2] == 'l' && data[i + 3] == 'r'
                    && data[i + 4] == 'n' && data[i + 5] == 'c' && data[i + 6] == 'l' && data[i + 7] == 'x') {
                int primaries = ((data[i + 8] & 0xFF) << 8) | (data[i + 9] & 0xFF);
                int transfer = ((data[i + 10] & 0xFF) << 8) | (data[i + 11] & 0xFF);
                int matrix = ((data[i + 12] & 0xFF) << 8) | (data[i + 13] & 0xFF);
                boolean fullRange = (data[i + 14] & 0x80) != 0;
                return new NclxColorInfo(primaries, transfer, matrix, fullRange);
            }
        }
        return null;
    }

    private static NclxColorInfo inferColorFromColorSpace(ColorSpace cs) {
        if (cs != null && cs.getName() != null) {
            String name = cs.getName().toLowerCase(Locale.US);
            if (name.contains("hlg")) {
                return new NclxColorInfo(9, 18, 9, true);
            }
            if (name.contains("pq") || name.contains("2084")) {
                return new NclxColorInfo(9, 16, 9, true);
            }
            if (name.contains("2020")) {
                return new NclxColorInfo(9, 13, 9, true);
            }
        }
        return new NclxColorInfo(1, 13, 1, true);
    }

    private static byte[] readHeadBytes(File file, int maxBytes) {
        try (RandomAccessFile raf = new RandomAccessFile(file, "r")) {
            int len = (int) Math.min(maxBytes, raf.length());
            byte[] buf = new byte[len];
            raf.readFully(buf);
            return buf;
        } catch (Exception ignored) {
            return null;
        }
    }

    // MediaMuxer adds the four-byte HEIF TIFF offset itself. Its input starts
    // with the six-byte JPEG Exif signature, then the unchanged TIFF directory.
    static ByteBuffer muxerExif(byte[] item) throws IOException {
        if (item.length < 12) throw new IOException("EXIF 数据不完整");
        int offset = ByteBuffer.wrap(item).getInt();
        if (offset < 0 || offset > item.length - 12) throw new IOException("EXIF 偏移无效");
        int tiff = 4 + offset;
        int magic = ByteBuffer.wrap(item).getInt(tiff);
        if (magic != 0x49492a00 && magic != 0x4d4d002a) throw new IOException("EXIF TIFF 头无效");
        ByteBuffer data = ByteBuffer.allocate(6 + item.length - tiff);
        data.putInt(0x45786966).putShort((short) 0);
        data.put(item, tiff, item.length - tiff);
        data.flip();
        return data;
    }

    /**
     * Extracts the raw ISOBMFF Exif item ([uint32 BE tiffOffset][Exif\0\0][TIFF...])
     * from a Sony .HIF file by parsing meta -> iinf/infe("Exif") + iloc.
     */
    public static byte[] extractIsoExifPayload(File file) {
        try (RandomAccessFile raf = new RandomAccessFile(file, "r")) {
            long fileLen = raf.length();
            int metaReadLen = (int) Math.min(64 * 1024, fileLen);
            byte[] head = new byte[metaReadLen];
            raf.readFully(head);
            long[] loc = findExifItemLocation(head);
            if (loc == null) return null;
            long offset = loc[0];
            long length = loc[1];
            if (offset < 0 || length < 12 || length > 2 * 1024 * 1024 || offset + length > fileLen) {
                return null;
            }
            byte[] payload = new byte[(int) length];
            raf.seek(offset);
            raf.readFully(payload);
            return payload;
        } catch (Exception ignored) {
            return null;
        }
    }

    /** Parses iinf/infe + iloc in ISOBMFF header bytes to locate the Exif item [offset, length]. */
    static long[] findExifItemLocation(byte[] data) {
        if (data == null || data.length < 64) return null;
        int exifItemId = findExifItemId(data);
        if (exifItemId < 0) return null;
        return findIlocExtent(data, exifItemId);
    }

    private static int findExifItemId(byte[] data) {
        for (int i = 4; i <= data.length - 16; i++) {
            if (data[i] == 'i' && data[i + 1] == 'n' && data[i + 2] == 'f' && data[i + 3] == 'e') {
                int version = data[i + 4] & 0xFF;
                if (version == 2 && i + 16 <= data.length) {
                    int itemId = ((data[i + 8] & 0xFF) << 8) | (data[i + 9] & 0xFF);
                    if (data[i + 12] == 'E' && data[i + 13] == 'x'
                            && data[i + 14] == 'i' && data[i + 15] == 'f') {
                        return itemId;
                    }
                } else if (version == 3 && i + 18 <= data.length) {
                    int itemId = ((data[i + 8] & 0xFF) << 24) | ((data[i + 9] & 0xFF) << 16)
                            | ((data[i + 10] & 0xFF) << 8) | (data[i + 11] & 0xFF);
                    if (data[i + 14] == 'E' && data[i + 15] == 'x'
                            && data[i + 16] == 'i' && data[i + 17] == 'f') {
                        return itemId;
                    }
                }
            }
        }
        return -1;
    }

    private static long[] findIlocExtent(byte[] data, int targetItemId) {
        for (int i = 4; i <= data.length - 16; i++) {
            if (data[i] == 'i' && data[i + 1] == 'l' && data[i + 2] == 'o' && data[i + 3] == 'c') {
                int boxSize = ((data[i - 4] & 0xFF) << 24) | ((data[i - 3] & 0xFF) << 16)
                        | ((data[i - 2] & 0xFF) << 8) | (data[i - 1] & 0xFF);
                int boxEnd = Math.min(data.length, i - 4 + boxSize);
                if (boxEnd <= i + 10) continue;

                int p = i + 4;
                int version = data[p] & 0xFF;
                p += 4; // version + flags
                int sizes1 = data[p++] & 0xFF;
                int sizes2 = data[p++] & 0xFF;
                int offsetSize = (sizes1 >>> 4) & 0xF;
                int lengthSize = sizes1 & 0xF;
                int baseOffsetSize = (sizes2 >>> 4) & 0xF;
                int indexSize = (version == 1 || version == 2) ? (sizes2 & 0xF) : 0;

                int itemCount;
                if (version < 2) {
                    if (p + 2 > boxEnd) return null;
                    itemCount = ((data[p] & 0xFF) << 8) | (data[p + 1] & 0xFF);
                    p += 2;
                } else {
                    if (p + 4 > boxEnd) return null;
                    itemCount = (int) readUnsigned(data, p, 4);
                    p += 4;
                }

                for (int idx = 0; idx < itemCount && p < boxEnd; idx++) {
                    int itemId;
                    if (version < 2) {
                        if (p + 2 > boxEnd) return null;
                        itemId = ((data[p] & 0xFF) << 8) | (data[p + 1] & 0xFF);
                        p += 2;
                    } else {
                        if (p + 4 > boxEnd) return null;
                        itemId = (int) readUnsigned(data, p, 4);
                        p += 4;
                    }
                    if (version == 1 || version == 2) {
                        p += 2; // construction_method
                    }
                    p += 2; // data_reference_index
                    long baseOffset = readUnsigned(data, p, baseOffsetSize);
                    p += baseOffsetSize;
                    if (p + 2 > boxEnd) return null;
                    int extentCount = ((data[p] & 0xFF) << 8) | (data[p + 1] & 0xFF);
                    p += 2;
                    for (int e = 0; e < extentCount; e++) {
                        if (version == 1 || version == 2) {
                            p += indexSize;
                        }
                        long extOffset = readUnsigned(data, p, offsetSize);
                        p += offsetSize;
                        long extLen = readUnsigned(data, p, lengthSize);
                        p += lengthSize;
                        if (itemId == targetItemId && e == 0) {
                            return new long[]{baseOffset + extOffset, extLen};
                        }
                    }
                }
            }
        }
        return null;
    }

    private static long readUnsigned(byte[] data, int offset, int size) {
        if (size <= 0 || offset + size > data.length) return 0L;
        long val = 0L;
        for (int i = 0; i < size; i++) {
            val = (val << 8) | (data[offset + i] & 0xFFL);
        }
        return val;
    }
}
