package com.mya1.transfer.ui;

import java.util.function.Supplier;

/**
 * One lifetime per tracking session. The USB receive time orders frames even
 * when decoding, inference and display run on different threads.
 */
final class LiveOrder<T,R> {
    record Frame<T>(T image, long receivedNs) {}
    private long offered, committed;
    private Frame<T> pending;
    private R ready;
    private boolean closed;
    private int replaced, late;

    private final java.util.function.Consumer<T> drop;
    LiveOrder(long startedNs) { this(startedNs, ignored -> {}); }
    LiveOrder(long startedNs, java.util.function.Consumer<T> drop) {
        offered=committed=startedNs;
        this.drop=drop;
    }

    synchronized boolean offer(T image,long receivedNs) {
        if (closed || receivedNs<=offered) return false;
        offered=receivedNs;
        if (pending!=null) { replaced++; drop.accept(pending.image()); }
        pending=new Frame<>(image,receivedNs);
        return true;
    }

    synchronized boolean pending() { return pending!=null; }

    synchronized Frame<T> take() {
        var next=pending;
        pending=null;
        return next;
    }

    synchronized boolean discardIfLate(Frame<T> frame) {
        if (!closed && frame.receivedNs()>committed) return false;
        late++;
        return true;
    }

    // Only accepted completions may mutate tracking history. Do not wait for
    // earlier work or discard every result just because a newer frame arrived.
    synchronized boolean finish(Frame<T> frame,Supplier<R> track) {
        if (discardIfLate(frame)) return false;
        boolean notify=ready==null;
        ready=track.get();
        committed=frame.receivedNs();
        return notify;
    }

    synchronized R poll() {
        R next=ready;
        ready=null;
        return next;
    }

    synchronized void close() {
        closed=true;
        if (pending!=null) drop.accept(pending.image());
        pending=null;
        ready=null;
    }

    synchronized int replaced() { return replaced; }
    synchronized int late() { return late; }
}
