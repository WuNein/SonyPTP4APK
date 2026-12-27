package com.mya1.transfer.export;

import android.media.MediaCodec;
import android.media.MediaCodecInfo;
import android.media.MediaFormat;
import android.os.SharedMemory;
import android.os.SystemClock;
import android.util.Log;

import java.io.File;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;

/** Fast path for the unrotated 3x3 Main10 grid written by the A1. */
final class SonyGridDecoder {
    static final int WIDTH = 8640, HEIGHT = 5760;
    private static final int W = WIDTH / 3, H = HEIGHT / 3;
    private static final int BYTES = W * H * 3;
    private static final int MAX_INPUT = 8 << 20;
    private static final long STEP = 33333;

    // Only accept this camera layout. Other ISOBMFF versions and transformations
    // must go through ImageDecoder, which handles orientation, profiles and crops.
    static long[][] grid(byte[] header, long length) {
        if (header.length < 2121) return null;
        ByteBuffer b = ByteBuffer.wrap(header);
        if (b.getInt(8) != 0x68656978 || b.getInt(36) != 0x53484946 // heix, SHIF
                || b.getInt(89) != 0x7069746d || b.getShort(97) != 10 // pitm
                || b.getInt(465) != 0x64696d67 || b.getInt(469) != 0x000a0009 // dimg
                || b.getInt(581) != 0x69726f74 || b.get(585) != 0 // irot
                || b.getInt(970) != 0x69737065 || b.getInt(978) != W || b.getInt(982) != H
                || b.getInt(1853) != 0x69646174 || b.getInt(1857) != 0x00000202 // idat
                || b.getShort(1861) != WIDTH || b.getShort(1863) != HEIGHT
                || b.getInt(1869) != 0x696c6f63 || b.getInt(1873) != 0x01000000
                || b.getInt(1877) != 0x4400000f) return null;
        long[][] extents = new long[9][2];
        long end = 4096;
        for (int n = 0; n < 9; n++) {
            int entry = 1881 + (4 + n) * 16;
            if (b.getShort(473 + n * 2) != n + 1 || b.getShort(entry) != n + 1
                    || b.getInt(entry + 2) != 0 || b.getShort(entry + 6) != 1) return null;
            long offset = Integer.toUnsignedLong(b.getInt(entry + 8));
            int size = b.getInt(entry + 12);
            if (offset < end || size < 6 || size > MAX_INPUT || offset + size > length) return null;
            extents[n][0] = offset;
            extents[n][1] = size;
            end = offset + size;
        }
        return extents;
    }

    static ByteBuffer decode(File file, long[][] tiles) {
        ByteBuffer frame = null;
        boolean complete = false;
        try (RandomAccessFile in = new RandomAccessFile(file, "r");
             SharedMemory memory = SharedMemory.create("MyA1-P010", 9 * BYTES)) {
            MediaFormat fmt = MediaFormat.createVideoFormat("video/hevc", W, H);
            fmt.setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatYUVP010);
            fmt.setInteger(MediaFormat.KEY_MAX_INPUT_SIZE, MAX_INPUT);
            fmt.setInteger(MediaFormat.KEY_PROFILE, MediaCodecInfo.CodecProfileLevel.HEVCProfileMain10);
            fmt.setInteger(MediaFormat.KEY_FRAME_RATE, 60);
            fmt.setInteger(MediaFormat.KEY_OPERATING_RATE, 120);
            fmt.setInteger(MediaFormat.KEY_PRIORITY, 0);
            MediaCodec codec = MediaCodec.createDecoderByType("video/hevc");
            try {
                if (!codec.getName().equals("c2.qti.hevc.decoder")) return null;
                codec.configure(fmt, null, null, 0);
                codec.start();
                frame = memory.mapReadWrite();
                pump(codec, in.getChannel(), tiles, frame);
            } finally {
                codec.release();
            }
            complete = true;
            return frame;
        } catch (Exception failure) {
            Log.w("MyA1", "HEVC 分块解码不可用，切回系统图片解码", failure);
            return null;
        } finally {
            if (!complete && frame != null) SharedMemory.unmap(frame);
        }
    }

    private static void pump(MediaCodec codec, FileChannel file, long[][] tiles, ByteBuffer frame)
            throws IOException {
        MediaCodec.BufferInfo info = new MediaCodec.BufferInfo();
        long deadline = SystemClock.elapsedRealtime() + 4000;
        int sent = 0, received = 0;
        boolean layoutOk = false;
        while (received < 9) {
            if (SystemClock.elapsedRealtime() > deadline) throw new IOException("HEVC timeout");
            int idx = sent < 9 ? codec.dequeueInputBuffer(0) : -1;
            if (idx >= 0) {
                ByteBuffer input = codec.getInputBuffer(idx);
                int size = (int)tiles[sent][1];
                input.clear();
                input.limit(size);
                file.position(tiles[sent][0]);
                while (input.hasRemaining()) if (file.read(input) <= 0) throw new IOException("Short tile");
                input.flip();
                annexB(input);
                codec.queueInputBuffer(idx, 0, size, sent * STEP,
                        sent == 8 ? MediaCodec.BUFFER_FLAG_END_OF_STREAM : 0);
                sent++;
            }
            int out = codec.dequeueOutputBuffer(info, idx >= 0 ? 0 : 1000);
            if (out == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                MediaFormat f = codec.getOutputFormat();
                layoutOk = f.getInteger(MediaFormat.KEY_COLOR_FORMAT) == MediaCodecInfo.CodecCapabilities.COLOR_FormatYUVP010
                        && f.getInteger(MediaFormat.KEY_WIDTH) == W && f.getInteger(MediaFormat.KEY_HEIGHT) == H
                        && f.getInteger(MediaFormat.KEY_STRIDE) == W * 2
                        && f.getInteger(MediaFormat.KEY_SLICE_HEIGHT) == H
                        && f.getInteger(MediaFormat.KEY_COLOR_RANGE) == MediaFormat.COLOR_RANGE_FULL;
            } else if (out >= 0) {
                try {
                    if (!layoutOk || info.size != BYTES || info.presentationTimeUs != received * STEP)
                        throw new IOException("Unexpected HEVC grid output");
                    ByteBuffer data = codec.getOutputBuffer(out);
                    if (data.remaining() != BYTES) throw new IOException("Unexpected P010 buffer");
                    frame.put(data);
                    received++;
                } finally {
                    codec.releaseOutputBuffer(out, false);
                }
            }
        }
        frame.flip();
    }

    // Slow fallback for non-interleaved encoder layouts. Matches grid_pixels in p010.c.
    static void unpack(ByteBuffer frame, int left, int top, int[] tile) {
        ByteBuffer src = frame.duplicate().order(ByteOrder.LITTLE_ENDIAN);
        for (int y = 0; y < 512; y++) {
            int sy = Math.min(top + y, HEIGHT - 1);
            for (int x = 0; x < 512; x++) {
                int sx = Math.min(left + x, WIDTH - 1);
                int base = (sy / H * 3 + sx / W) * BYTES;
                int luma = base + ((sy % H) * W + sx % W) * 2;
                int uv = base + (W * H + (sy % H / 2) * W + (sx % W & ~1)) * 2;
                int value = (((src.getShort(luma) & 65535) >> 6) * 255 >> 4) + 32;
                int u = (src.get(uv + 1) & 255) - 128;
                int v = (src.get(uv + 3) & 255) - 128;
                int r = clamp(value + 90 * v);
                int g = clamp(value - 22 * u - 46 * v);
                int b = clamp(value + 113 * u);
                tile[y * 512 + x] = r | (g << 10) | (b << 20);
            }
        }
    }

    private static int clamp(int value) {
        return Math.max(0, Math.min(1023, value >> 4));
    }

    static void annexB(ByteBuffer data) throws IOException {
        data.order(ByteOrder.BIG_ENDIAN);
        for (int pos = 0; pos < data.limit();) {
            if (data.limit() - pos < 6) throw new IOException("Short NAL");
            int size = data.getInt(pos);
            if (size < 2 || size > data.limit() - pos - 4) throw new IOException("Invalid NAL");
            if (pos == 0 && (data.get(4) & 126) != 64) throw new IOException("Missing VPS");
            data.putInt(pos, 1);
            pos += size + 4;
        }
    }
}
