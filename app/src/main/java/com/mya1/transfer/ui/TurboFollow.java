package com.mya1.transfer.ui;

import java.util.Arrays;
import java.util.Locale;

/** PTP thread only. A retransmission never becomes a new motion observation. */
final class TurboFollow {
    private long lock, sampleNs, lastFrameNs, blockedUntil;
    private float x, y, vx, vy;
    private long analysisNs, queueNs;
    private int samples, count, slowFrames;
    private final long[][] stats = new long[4][60];

    void observe(long token, long received, float nextX, float nextY) {
        long dt = received - sampleNs;
        if (token != lock || sampleNs == 0 || received == 0 || dt < 5_000_000L || dt > 90_000_000L) {
            vx = vy = 0f;
        } else {
            vx = velocity(vx, (nextX - x) * 1e9f / dt);
            vy = velocity(vy, (nextY - y) * 1e9f / dt);
        }
        x = nextX;
        y = nextY;
        lock = token;
        sampleNs = received;
    }

    private static float velocity(float old, float current) {
        if (current * old < 0 || Math.abs(current) < .04f) return 0;
        return .45f * old + .55f * current;
    }

    float vx() { return vx; }
    float vy() { return vy; }

    // Continue a moving proposal for at most two AF ticks, then hold that position.
    // Always project from the last real point, never integrate a previous keep-alive.
    private static float project(float point, float v, long elapsed) {
        float step = v * Math.min(16_666_667L, Math.max(0L, elapsed)) * 1e-9f;
        return Math.max(0f, Math.min(1f, point + Math.max(-.025f, Math.min(.025f, step))));
    }
    float holdX(long elapsed) { return project(x,vx,elapsed); }
    float holdY(long elapsed) { return project(y,vy,elapsed); }

    // Yield only if a fast inference can make this outgoing request. Back off
    // when the extra wait stretches the frame period beyond 15 ms.
    int windowMs(long now) {
        long gap = now - lastFrameNs;
        lastFrameNs = now;
        if (gap > 15_000_000L) {
            if (++slowFrames >= 3) blockedUntil = now + 500_000_000L;
        } else slowFrames = 0;
        if (samples < 4 || now < blockedUntil || analysisNs > 7_000_000L) return 0;
        if (queueNs < 2_000_000L && gap > 14_000_000L) return 0;
        return (int)Math.min(8L, analysisNs / 1_000_000L + 2);
    }

    String record(long received, long queued, long dispatch, long reply) {
        long processing = queued - received, wait = dispatch - queued;
        analysisNs = samples == 0 ? processing : (analysisNs * 3 + processing) / 4;
        queueNs = samples == 0 ? wait : (queueNs * 3 + wait) / 4;
        samples++;
        stats[0][count] = dispatch - received;
        stats[1][count] = processing;
        stats[2][count] = wait;
        stats[3][count] = reply - dispatch;
        if (++count < 60) return null;
        count = 0;
        for (long[] row : stats) Arrays.sort(row);
        return String.format(Locale.US,
                "Turbo 60 次移点 P50/P95 ms · 收帧到发起 %.1f/%.1f · 分析 %.1f/%.1f · 排队 %.1f/%.1f · 取帧事务 %.1f/%.1f",
                stats[0][29]/1e6,stats[0][56]/1e6,stats[1][29]/1e6,stats[1][56]/1e6,
                stats[2][29]/1e6,stats[2][56]/1e6,stats[3][29]/1e6,stats[3][56]/1e6);
    }
}
