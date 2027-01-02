package com.mya1.transfer.ui;

/** PTP reader thread only. Target identity, not coordinate changes, owns S1. */
final class TrackingAf {
    interface Switch { void set(boolean pressed) throws Exception; }
    private final Switch s1;
    private long owner;

    TrackingAf(Switch s1) { this.s1 = s1; }
    boolean held() { return owner!=0; }

    void sync(long target) throws Exception {
        if (target==owner) return;
        if (owner!=0) {
            s1.set(false);
            owner=0;
        }
        if (target!=0) {
            // A missing ACK can still mean the camera acted. Attempt release on failure.
            owner=target;
            try {
                s1.set(true);
            } catch (Exception failed) {
                try { sync(0); } catch (Exception release) { failed.addSuppressed(release); }
                throw failed;
            }
        }
    }
}
