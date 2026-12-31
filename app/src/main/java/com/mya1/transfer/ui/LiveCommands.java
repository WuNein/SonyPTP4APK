package com.mya1.transfer.ui;

import java.util.ArrayDeque;
import java.util.function.LongConsumer;

/** UI enqueues, the PTP reader executes outside the lock. One queue per live session. */
final class LiveCommands {
    private final ArrayDeque<Runnable> pending = new ArrayDeque<>();
    private boolean replaceable;
    private long focusVersion;
    private int merged;

    synchronized void add(Runnable command) {
        pending.addLast(command);
        // Never move a focus change across a shutter, property change or other command.
        replaceable = false;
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
