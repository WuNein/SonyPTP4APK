package com.mya1.transfer.ui;

import android.graphics.Bitmap;

/**
 * Lightweight general-object Appearance Re-ID descriptor (works for any subject class:
 * people, vehicles, birds, pets, planes, products).
 *
 * Extracts a 3-band (top / middle / bottom) spatial HSV color-luminance histogram
 * from the inner 75% core of a normalized bounding box (trimming outer background edges):
 * - Per band: 12 chromatic hue bins (saturation-weighted) + 4 achromatic luminance bins = 16 bins
 * - 3 bands × 16 bins = 48 floats, L1-normalized per band.
 *
 * Similarity combines spatial band Bhattacharyya overlap (65%) with shift/occlusion-tolerant
 * global Bhattacharyya overlap (35%), returning a score in [0, 1].
 */
final class AppearanceDescriptor {
    static final int BANDS = 3;
    static final int HUE_BINS = 12;
    static final int GRAY_BINS = 4;
    static final int BINS_PER_BAND = HUE_BINS + GRAY_BINS; // 16
    static final int DIM = BANDS * BINS_PER_BAND;          // 48

    private static final int SAMPLE_COLS = 12;
    private static final int SAMPLE_ROWS = 12; // 4 rows per horizontal band
    private static final float MARGIN = 0.125f; // Trim outer 12.5% per side to reject background

    private AppearanceDescriptor() {}

    /**
     * Fast strided extraction directly from an Android ARGB_8888 Bitmap.
     * Reuses {@code rowBuf} (length >= bitmap width) to avoid per-box allocations.
     */
    static float[] extract(Bitmap bmp, Tracks.Box box, int[] rowBuf) {
        if (bmp == null || box == null || bmp.isRecycled()) return null;
        int imgW = bmp.getWidth();
        int imgH = bmp.getHeight();
        if (imgW < 4 || imgH < 4) return null;

        float innerW = box.w() * (1f - 2f * MARGIN);
        float innerH = box.h() * (1f - 2f * MARGIN);
        int x0 = clampInt(Math.round((box.x() - innerW * 0.5f) * imgW), 0, imgW - 1);
        int x1 = clampInt(Math.round((box.x() + innerW * 0.5f) * imgW), x0 + 1, imgW);
        int y0 = clampInt(Math.round((box.y() - innerH * 0.5f) * imgH), 0, imgH - 1);
        int y1 = clampInt(Math.round((box.y() + innerH * 0.5f) * imgH), y0 + 1, imgH);
        int cropW = x1 - x0;
        int cropH = y1 - y0;
        if (cropW < 2 || cropH < 2) return null;

        int[] buf = (rowBuf != null && rowBuf.length >= cropW) ? rowBuf : new int[cropW];
        float[] hist = new float[DIM];
        float[] bandSum = new float[BANDS];

        int rows = Math.min(SAMPLE_ROWS, cropH);
        int cols = Math.min(SAMPLE_COLS, cropW);
        for (int r = 0; r < rows; r++) {
            int y = y0 + (int) (((r + 0.5f) * cropH) / rows);
            if (y >= imgH) y = imgH - 1;
            int band = Math.min(BANDS - 1, (r * BANDS) / rows);
            bmp.getPixels(buf, 0, cropW, x0, y, cropW, 1);
            for (int c = 0; c < cols; c++) {
                int xOff = (int) (((c + 0.5f) * cropW) / cols);
                if (xOff >= cropW) xOff = cropW - 1;
                accumulatePixel(hist, bandSum, band, buf[xOff]);
            }
        }
        return normalizeBands(hist, bandSum);
    }

    /** Pure-JVM extraction from a packed ARGB int[] buffer (for unit tests and offline tools). */
    static float[] extractFromArgb(int[] argb, int imgW, int imgH, Tracks.Box box) {
        if (argb == null || box == null || imgW < 4 || imgH < 4 || argb.length < imgW * imgH) {
            return null;
        }
        float innerW = box.w() * (1f - 2f * MARGIN);
        float innerH = box.h() * (1f - 2f * MARGIN);
        int x0 = clampInt(Math.round((box.x() - innerW * 0.5f) * imgW), 0, imgW - 1);
        int x1 = clampInt(Math.round((box.x() + innerW * 0.5f) * imgW), x0 + 1, imgW);
        int y0 = clampInt(Math.round((box.y() - innerH * 0.5f) * imgH), 0, imgH - 1);
        int y1 = clampInt(Math.round((box.y() + innerH * 0.5f) * imgH), y0 + 1, imgH);
        int cropW = x1 - x0;
        int cropH = y1 - y0;
        if (cropW < 2 || cropH < 2) return null;

        float[] hist = new float[DIM];
        float[] bandSum = new float[BANDS];

        int rows = Math.min(SAMPLE_ROWS, cropH);
        int cols = Math.min(SAMPLE_COLS, cropW);
        for (int r = 0; r < rows; r++) {
            int y = y0 + (int) (((r + 0.5f) * cropH) / rows);
            if (y >= imgH) y = imgH - 1;
            int band = Math.min(BANDS - 1, (r * BANDS) / rows);
            int rowStart = y * imgW + x0;
            for (int c = 0; c < cols; c++) {
                int xOff = (int) (((c + 0.5f) * cropW) / cols);
                if (xOff >= cropW) xOff = cropW - 1;
                accumulatePixel(hist, bandSum, band, argb[rowStart + xOff]);
            }
        }
        return normalizeBands(hist, bandSum);
    }

    /**
     * Similarity in [0, 1] between two normalized appearance descriptors.
     * Combines spatial band-aligned Bhattacharyya (65%) + global Bhattacharyya (35%).
     */
    static float similarity(float[] a, float[] b) {
        if (a == null || b == null || a.length != DIM || b.length != DIM) return -1f;
        float spatialSum = 0f;
        float[] gA = new float[BINS_PER_BAND];
        float[] gB = new float[BINS_PER_BAND];

        for (int band = 0; band < BANDS; band++) {
            int base = band * BINS_PER_BAND;
            float bandBc = 0f;
            for (int i = 0; i < BINS_PER_BAND; i++) {
                float va = a[base + i];
                float vb = b[base + i];
                if (va > 0f && vb > 0f) {
                    bandBc += (float) Math.sqrt(va * vb);
                }
                gA[i] += va;
                gB[i] += vb;
            }
            spatialSum += bandBc;
        }
        float spatialSim = spatialSum / BANDS;

        float globalBc = 0f;
        float invBands = 1f / BANDS;
        for (int i = 0; i < BINS_PER_BAND; i++) {
            float va = gA[i] * invBands;
            float vb = gB[i] * invBands;
            if (va > 0f && vb > 0f) {
                globalBc += (float) Math.sqrt(va * vb);
            }
        }
        float sim = 0.75f * spatialSim + 0.25f * globalBc;
        return Math.max(0f, Math.min(1f, sim));
    }

    /** Blends {@code fresh} into {@code template} in place with EMA factor {@code alpha} and re-normalizes. */
    static void blendInPlace(float[] template, float[] fresh, float alpha) {
        if (template == null || fresh == null || template.length != DIM || fresh.length != DIM) return;
        float keep = 1f - alpha;
        for (int band = 0; band < BANDS; band++) {
            int base = band * BINS_PER_BAND;
            float sum = 0f;
            for (int i = 0; i < BINS_PER_BAND; i++) {
                float v = template[base + i] * keep + fresh[base + i] * alpha;
                template[base + i] = v;
                sum += v;
            }
            if (sum > 1e-6f) {
                float inv = 1f / sum;
                for (int i = 0; i < BINS_PER_BAND; i++) template[base + i] *= inv;
            }
        }
    }

    private static void accumulatePixel(float[] hist, float[] bandSum, int band, int argb) {
        int r = (argb >> 16) & 0xFF;
        int g = (argb >> 8) & 0xFF;
        int b = argb & 0xFF;

        int max = Math.max(r, Math.max(g, b));
        int min = Math.min(r, Math.min(g, b));
        int delta = max - min;
        float val = max / 255f;
        float sat = max == 0 ? 0f : (float) delta / max;

        int base = band * BINS_PER_BAND;
        // Soft split between chromatic hue bins and achromatic luminance bins so
        // gray/white/black objects still get crisp luminance signatures while colorful
        // objects get sharp hue separation without brittle hard-threshold jumps.
        float chromaWeight = smoothStep(0.14f, 0.34f, sat) * smoothStep(0.10f, 0.25f, val);
        float grayWeight = 1f - chromaWeight;

        if (chromaWeight > 0.001f && delta > 0) {
            float hue;
            if (max == r) {
                hue = ((float) (g - b) / delta);
                if (hue < 0f) hue += 6f;
            } else if (max == g) {
                hue = ((float) (b - r) / delta) + 2f;
            } else {
                hue = ((float) (r - g) / delta) + 4f;
            }
            float binF = hue * (HUE_BINS / 6f);
            int b0 = ((int) Math.floor(binF)) % HUE_BINS;
            if (b0 < 0) b0 += HUE_BINS;
            int b1 = (b0 + 1) % HUE_BINS;
            float frac = binF - (float) Math.floor(binF);
            hist[base + b0] += chromaWeight * (1f - frac);
            hist[base + b1] += chromaWeight * frac;
        } else {
            grayWeight = 1f;
        }

        if (grayWeight > 0.001f) {
            float luma = (0.299f * r + 0.587f * g + 0.114f * b) / 255f;
            int gb = clampInt((int) (luma * GRAY_BINS), 0, GRAY_BINS - 1);
            hist[base + HUE_BINS + gb] += grayWeight;
        }
        bandSum[band] += 1f;
    }

    private static float[] normalizeBands(float[] hist, float[] bandSum) {
        for (int band = 0; band < BANDS; band++) {
            float s = bandSum[band];
            if (s <= 1e-6f) return null;
            int base = band * BINS_PER_BAND;
            float inv = 1f / s;
            for (int i = 0; i < BINS_PER_BAND; i++) {
                hist[base + i] *= inv;
            }
        }
        return hist;
    }

    private static float smoothStep(float edge0, float edge1, float x) {
        if (x <= edge0) return 0f;
        if (x >= edge1) return 1f;
        float t = (x - edge0) / (edge1 - edge0);
        return t * t * (3f - 2f * t);
    }

    private static int clampInt(int v, int lo, int hi) {
        return Math.max(lo, Math.min(hi, v));
    }
}
