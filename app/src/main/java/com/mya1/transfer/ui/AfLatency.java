package com.mya1.transfer.ui;

import java.util.Arrays;
import java.util.Locale;

/** Single PTP writer. The AI thread reads only the estimated decision-to-ACK interval. */
final class AfLatency {
    volatile long returnNs = 4_000_000L;
    private final long[][] times = new long[4][60];
    private int count;
    private long spotAnalysisNs;

    // Called only on the PTP reader. Start at 8 ms for the first observations.
    // A long inference goes back to the existing in-flight scheduling path.
    int spotWindowMs() {
        if (spotAnalysisNs == 0) return 8;
        if (spotAnalysisNs > 10_000_000L) return 0;
        return (int) (spotAnalysisNs / 1_000_000L) + 2;
    }

    void observeSpot(long processingNs) {
        long sample = Math.min(20_000_000L, Math.max(1L, processingNs));
        spotAnalysisNs = spotAnalysisNs == 0 ? sample : (7 * spotAnalysisNs + sample) / 8;
    }

    static long horizon(long processingNs, long returnNs) {
        return horizon(processingNs, returnNs, false);
    }

    static long horizon(long processingNs, long returnNs, boolean turbo) {
        // Stock JPEG Live View has ~64 ms optical+ISP+JPEG lag; Turbo H_MONI DMA is ~10 ms.
        long baseCaptureNs = turbo ? 10_000_000L : 64_000_000L;
        long maxExtraNs = turbo ? 30_000_000L : 36_000_000L;
        return baseCaptureNs + Math.min(maxExtraNs, Math.max(0L, processingNs + returnNs));
    }

    String record(long received, long queued, long dispatch, long ack) {
        returnNs += (Math.min(25_000_000L, ack - queued) - returnNs) / 8;
        times[0][count] = queued - received;
        times[1][count] = dispatch - queued;
        times[2][count] = ack - dispatch;
        times[3][count] = ack - received;
        if (++count < times[0].length) return null;
        count = 0;
        for (long[] row : times) Arrays.sort(row);
        return String.format(Locale.US,
                "AI 60 次移点 P50/P95 ms · 收帧到确认 %.1f/%.1f · 解码及分析 %.1f/%.1f · 排队 %.1f/%.1f · 发令到确认 %.1f/%.1f",
                times[3][29]/1e6,times[3][56]/1e6,times[0][29]/1e6,times[0][56]/1e6,
                times[1][29]/1e6,times[1][56]/1e6,times[2][29]/1e6,times[2][56]/1e6);
    }
}
