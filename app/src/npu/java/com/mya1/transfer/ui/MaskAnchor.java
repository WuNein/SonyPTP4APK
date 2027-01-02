package com.mya1.transfer.ui;

import java.nio.FloatBuffer;

/**
 * Refine the rectangular model's mask centroid against the texture at first lock.
 * Search near the current segmentation, never around the previous position: a
 * fast translation need not fit in the search radius. No inter-frame averaging.
 */
final class MaskAnchor {
    private static final int W = 768, H = 512, GRID = 5, STRIDE = 3, RADIUS = 20;
    private static final int PAD = GRID * STRIDE + RADIUS, SIDE = 2 * PAD + 1;
    private static final int N = (2 * GRID + 1) * (2 * GRID + 1);
    private final float[] tile = new float[SIDE * SIDE];
    private final float[] template = new float[N];
    private final int[] offsets = new int[N];
    private final float[] scores = new float[(RADIUS + 1) * (RADIUS + 1)];
    private float energy, fracX, fracY;
    private int count;
    private float offsetX, offsetY;
    private long lastMatch;

    void clear() { count = 0; lastMatch = 0; }

    private static boolean inside(FloatBuffer masks, int base, int x, int y) {
        return masks.get(base + (y / 4) * (W / 4) + x / 4) > 0f;
    }

    // The encoder already has a normalized green plane. Read a small region
    // and leave the buffer in the state the next inference expects.
    private void read(FloatBuffer image, int x, int y) {
        int saved = image.position();
        int start = W * H + (y - PAD) * W + x - PAD;
        for (int i = 0; i < SIDE; i++) {
            image.position(start + i * W);
            image.get(tile, i * SIDE, SIDE);
        }
        image.position(saved);
    }

    private static boolean valid(int x, int y) {
        return x >= PAD && x < W - PAD && y >= PAD && y < H - PAD;
    }

    void seed(FloatBuffer image, FloatBuffer masks, int best, float[] stats) {
        clear();
        float x = stats[1] * W - .5f, y = stats[2] * H - .5f;
        int cx = Math.round(x), cy = Math.round(y);
        if (stats[0] <= 0 || !valid(cx, cy)) return;
        int base = best * (W / 4) * (H / 4);
        read(image, cx, cy);
        float sum = 0;
        for (int j = -GRID; j <= GRID; j++) {
            for (int i = -GRID; i <= GRID; i++) {
                int dx = i * STRIDE, dy = j * STRIDE;
                if (!inside(masks, base, cx + dx, cy + dy)) continue;
                int index = (PAD + dy) * SIDE + PAD + dx;
                offsets[count] = index;
                template[count++] = tile[index];
                sum += tile[index];
            }
        }
        if (count < 60) { clear(); return; }
        float mean = sum / count;
        energy = 0;
        for (int i = 0; i < count; i++) {
            template[i] -= mean;
            energy += template[i] * template[i];
        }
        if (energy < count * .0016f) clear();
        fracX = x - cx;
        fracY = y - cy;
    }

    // Squared positive normalized cross-correlation, insensitive to exposure offsets.
    private float score(int shift) {
        float sum = 0, sq = 0, dot = 0;
        for (int i = 0; i < count; i++) {
            float v = tile[offsets[i] + shift];
            sum += v;
            sq += v * v;
            dot += v * template[i];
        }
        float variance = sq - sum * sum / count;
        if (dot <= 0 || variance < energy * .16f || variance > energy * 6.25f) return 0;
        return dot * dot / (energy * variance);
    }

    boolean refine(FloatBuffer image, FloatBuffer masks, int best, float[] stats, long now) {
        return match(image, masks, best, stats, now, false);
    }

    // Before segmentation, accept only a distinct, strong texture match.
    // No offset fallback and no access to the previous frame's mask.
    boolean locate(FloatBuffer image, float[] stats) {
        return match(image, null, 0, stats, 0, true);
    }

    private boolean match(FloatBuffer image, FloatBuffer masks, int best, float[] stats, long now, boolean early) {
        if (count == 0 || stats[0] <= 0) { lastMatch = 0; return false; }
        int cx = Math.round(stats[1] * W - .5f), cy = Math.round(stats[2] * H - .5f);
        if (!valid(cx, cy)) { lastMatch = 0; return false; }
        int base = best * (W / 4) * (H / 4);
        int rx = Math.min(RADIUS, (int)((stats[5] - stats[3]) * W * .25f));
        int ry = Math.min(RADIUS, (int)((stats[6] - stats[4]) * H * .25f));
        int ix = 0, iy = 0, k = 0;
        float top = 0;
        read(image, cx, cy);
        for (int y = -ry; y <= ry; y += 2) {
            for (int x = -rx; x <= rx; x += 2) {
                float s = early || inside(masks, base, cx+x, cy+y) ? score(y * SIDE + x) : 0;
                scores[k++] = s;
                if (s > top) { top = s; ix = x; iy = y; }
            }
        }
        if (top < .36f) { lastMatch = 0; return false; }
        int bx = ix, by = iy;
        for (int y = iy-1; y <= iy+1; y++) {
            for (int x = ix-1; x <= ix+1; x++) {
                if (Math.abs(x)>rx || Math.abs(y)>ry || (!early && !inside(masks, base, cx+x, cy+y))) continue;
                float s = score(y * SIDE + x);
                if (s > top) { top = s; bx = x; by = y; }
            }
        }
        boolean reliable = top >= .72f;
        // Reject repetitive patterns with competing peaks away from the best match.
        k = 0;
        for (int y = -ry; y <= ry; y += 2) {
            for (int x = -rx; x <= rx; x += 2) {
                float s = scores[k++];
                if ((Math.abs(bx-x)>4 || Math.abs(by-y)>4) && s > top * .90f) reliable = false;
            }
        }
        if (early) {
            if (!reliable || top < .85f || Math.abs(bx)>=rx || Math.abs(by)>=ry) return false;
            stats[1] = (cx + bx + fracX + .5f) / W;
            stats[2] = (cy + by + fracY + .5f) / H;
            return true;
        }
        if (reliable) {
            offsetX = cx + bx + fracX + .5f - stats[1] * W;
            offsetY = cy + by + fracY + .5f - stats[2] * H;
            lastMatch = now;
        } else {
            // Bridge ambiguous frames with the last offset on the *current* mask.
            // Never freeze the screen coordinate or continue through occlusion.
            long age = now - lastMatch;
            if (lastMatch == 0 || age <= 0 || age >= 100_000_000L) return false;
            float weight = Math.min(1f, (100_000_000L - age) / 80_000_000f);
            float x = stats[1] * W + weight * offsetX;
            float y = stats[2] * H + weight * offsetY;
            if (Math.abs(x-cx)>rx || Math.abs(y-cy)>ry || !inside(masks, base, (int)x, (int)y)) return false;
            stats[1] = x / W;
            stats[2] = y / H;
            return true;
        }
        stats[1] += offsetX / W;
        stats[2] += offsetY / H;
        return true;
    }
}
