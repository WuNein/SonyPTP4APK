package com.mya1.transfer.ptp;

import android.graphics.Bitmap;

/**
 * NEON-accelerated UYVY (4:2:2 packed, Sony H_MONI native format) -> ARGB_8888 Bitmap converter.
 * Uses libmya1p010.so (present in both plain and npu flavors) with pure-Java fallback.
 */
public final class TurboYuv {
    private static final boolean NATIVE_OK;

    static {
        boolean loaded = false;
        try {
            System.loadLibrary("mya1p010");
            loaded = true;
        } catch (UnsatisfiedLinkError ignored) {
        }
        NATIVE_OK = loaded;
    }

    private TurboYuv() {}

    private static native boolean uyvyToBitmapNative(
            byte[] uyvy, int offset, int length,
            int width, int height, int stridePixels, Bitmap dst);

    /**
     * Converts packed UYVY bytes into an existing ARGB_8888 mutable Bitmap of exact (width, height).
     * Runs in ~0.25 ms for 640x426 on Snapdragon 8 Elite via ARM64 NEON.
     */
    public static boolean uyvyToBitmap(
            byte[] uyvy, int offset, int length,
            int width, int height, int stridePixels, Bitmap dst) {
        if (uyvy == null || dst == null || width <= 0 || height <= 0 || (width & 1) != 0) {
            return false;
        }
        int stride = Math.max(width, stridePixels);
        long need = (long) height * stride * 2L;
        if (offset < 0 || length < need || offset > uyvy.length - length) {
            return false;
        }
        if (dst.getWidth() != width || dst.getHeight() != height
                || dst.getConfig() != Bitmap.Config.ARGB_8888 || !dst.isMutable()) {
            return false;
        }
        if (NATIVE_OK && uyvyToBitmapNative(uyvy, offset, length, width, height, stride, dst)) {
            return true;
        }
        return uyvyToBitmapJava(uyvy, offset, width, height, stride, dst);
    }

    static boolean uyvyToBitmapJava(
            byte[] uyvy, int offset, int width, int height, int stridePixels, Bitmap dst) {
        int[] row = new int[width];
        int rowBytes = stridePixels * 2;
        for (int y = 0; y < height; y++) {
            int base = offset + y * rowBytes;
            for (int x = 0; x < width; x += 2) {
                int i = base + x * 2;
                int u = (uyvy[i] & 0xFF) - 128;
                int y0 = uyvy[i + 1] & 0xFF;
                int v = (uyvy[i + 2] & 0xFF) - 128;
                int y1 = uyvy[i + 3] & 0xFF;
                int rOff = (359 * v + 128) >> 8;
                int gOff = (88 * u + 183 * v + 128) >> 8;
                int bOff = (454 * u + 128) >> 8;
                row[x] = argb(y0 + rOff, y0 - gOff, y0 + bOff);
                row[x + 1] = argb(y1 + rOff, y1 - gOff, y1 + bOff);
            }
            dst.setPixels(row, 0, width, 0, y, width, 1);
        }
        return true;
    }

    private static int argb(int r, int g, int b) {
        int cr = r < 0 ? 0 : (r > 255 ? 255 : r);
        int cg = g < 0 ? 0 : (g > 255 ? 255 : g);
        int cb = b < 0 ? 0 : (b > 255 ? 255 : b);
        return 0xFF000000 | (cr << 16) | (cg << 8) | cb;
    }
}
