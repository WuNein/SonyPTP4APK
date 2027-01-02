package com.mya1.transfer.ui;

import java.util.function.LongSupplier;

/** Keep preview reads on the PTP thread without scheduling controls inside an S1 pulse. */
final class LiveAfHold {
    interface Read { int frame(int timeoutMs) throws InterruptedException; }
    interface Sleep { void waitMs(int millis) throws InterruptedException; }

    static void run(int durationMs, LongSupplier clock, Read read, Sleep sleep)
            throws InterruptedException {
        long end = clock.getAsLong() + durationMs * 1_000_000L;
        while (true) {
            int left = remaining(end, clock);
            if (left <= 0) return;
            // Leave room for a full transfer before release. The USB timeout
            // applies per operation, so an unhealthy device can still overrun.
            if (left <= 40) {
                sleep.waitMs(left);
                return;
            }
            int delay = read.frame(Math.min(100, left));
            if (delay > 0) {
                left = remaining(end, clock);
                if (left <= 0) return;
                sleep.waitMs(Math.min(delay, left));
            }
        }
    }

    private static int remaining(long end, LongSupplier clock) {
        return (int)((end - clock.getAsLong() + 999_999L) / 1_000_000L);
    }
}
