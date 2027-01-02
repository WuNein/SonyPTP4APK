package com.mya1.transfer.ptp;

import java.util.ArrayDeque;

/** Successful AF position transactions in (now - 1s, now], on the PTP thread. */
final class FocusRate {
    private final ArrayDeque<Long> times = new ArrayDeque<>();
    int acknowledge(long nowNs) {
        while (!times.isEmpty() && nowNs-times.getFirst()>=1_000_000_000L) times.removeFirst();
        times.addLast(nowNs);
        return times.size();
    }
    void reset() { times.clear(); }
}
