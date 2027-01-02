package com.mya1.transfer.ui;

import java.util.ArrayDeque;
import java.util.function.LongConsumer;

/** UI enqueues, the PTP reader executes outside the lock. One queue per live session. */
final class LiveCommands {
    private final ArrayDeque<Runnable> pending = new ArrayDeque<>();
    private boolean replaceable;
    private long focusVersion;
    private int merged;
    private long completedNs = Long.MIN_VALUE;

    synchronized void add(Runnable command) {
        pending.addLast(command);
        // Never move a focus change across a shutter, property change or other command.
        replaceable = false;
        notifyAll();
    }

    synchronized void focus(boolean cancel, LongConsumer command) {
        if (replaceable) {
            pending.removeLast();
            merged++;
        }
        long version = ++focusVersion;
        pending.addLast(() -> command.accept(version));
        // A cancel must still reach the body before a subsequent new selection.
        replaceable = !cancel;
        notifyAll();
    }

    // A late decoder or NPU completion must never release a newer frame's window.
    synchronized void signalAiDone(long receivedNs) {
        completedNs = Math.max(completedNs, receivedNs);
        notifyAll();
    }

    /**
     * Gives AI AF commands strict priority over fetching the next Live View frame:
     * waits up to maxMillis for either an AF command to arrive or AI to signal no update needed.
     */
    synchronized boolean awaitAfWindow(long receivedNs, int maxMillis) throws InterruptedException {
        if (maxMillis <= 0) return !pending.isEmpty();
        long deadline = receivedNs + maxMillis * 1_000_000L;
        while (pending.isEmpty() && completedNs < receivedNs) {
            long remNs = deadline - System.nanoTime();
            if (remNs <= 0L) break;
            wait(remNs / 1_000_000L, (int) (remNs % 1_000_000L));
        }
        return !pending.isEmpty();
    }

    /**
     * Predictive Turbo AF yield: waits up to maxMillis from NOW for an in-flight AI frame
     * (with receivedNs == frameNs) to emit an AF command or finish with no update.
     */
    synchronized boolean awaitAfWindowFromNow(long frameNs, int maxMillis) throws InterruptedException {
        if (maxMillis <= 0) return !pending.isEmpty();
        long deadline = System.nanoTime() + maxMillis * 1_000_000L;
        while (pending.isEmpty() && completedNs < frameNs) {
            long remNs = deadline - System.nanoTime();
            if (remNs <= 0L) break;
            wait(remNs / 1_000_000L, (int) (remNs % 1_000_000L));
        }
        return !pending.isEmpty();
    }

    // Check and wait under one lock so a tap just before the wait cannot be lost.
    synchronized void awaitCommand(int millis) throws InterruptedException {
        if (millis > 0 && pending.isEmpty()) wait(millis);
    }

    /** Wakes the PTP reader loop immediately (e.g. to release S1 on target loss). */
    synchronized void wake() {
        notifyAll();
    }

    synchronized int size() { return pending.size(); }

    synchronized Runnable poll() {
        Runnable command = pending.pollFirst();
        if (pending.isEmpty()) replaceable = false;
        return command;
    }

    synchronized boolean current(long version) { return version == focusVersion; }
    synchronized int merged() { return merged; }
}
