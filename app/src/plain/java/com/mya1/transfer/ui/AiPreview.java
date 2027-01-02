package com.mya1.transfer.ui;

import com.mya1.transfer.databinding.ActivityRemoteLiveViewBinding;

/** No inference dependencies in the ordinary build. */
final class AiPreview {
    interface Callbacks {
        default void onFollow(float x, float y) { onFollow(x, y, 0.12f, 0.14f, 0L); }
        default void onFollow(float x, float y, long receivedNs) { onFollow(x, y, 0.12f, 0.14f, receivedNs); }
        void onFollow(float x, float y, float boxW, float boxH, long receivedNs);
        default long returnNs() { return 4_000_000L; }
        default boolean isTurbo() { return false; }
        default boolean quickSpot() { return false; }
        void onSearching();
        void onUnlocked();
        default void onFrameAnalyzed(long receivedNs) {}
    }

    AiPreview(ActivityRemoteLiveViewBinding binding, Callbacks callbacks) {}
    boolean select(float x, float y, LiveImage displayed) { return false; }
    void unlock() {}
    void requestFollowRefresh() {}
    long lockToken() { return 0; }
    int afPriorityWaitMs() { return 0; }
    int turboAfWaitMs(long[] frameNsOut) { return 0; }
    boolean quickSpotReady() { return false; }
    void afState(long token, boolean pressed) {}
    void offer(LiveImage frame, long receivedNs) { frame.release(); }
    boolean halfPreview() { return false; }
    void stop() {}
    static void addVideoTest(MainActivity activity, android.view.View anchor) {}
}
