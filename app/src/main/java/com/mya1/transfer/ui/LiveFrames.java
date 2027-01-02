package com.mya1.transfer.ui;

import com.mya1.transfer.ptp.LiveViewBuffer;
import com.mya1.transfer.ptp.SonyRemoteControl.JpegSlice;
import com.mya1.transfer.ptp.TurboBridgeProtocol;
import java.util.ArrayDeque;
import java.nio.ByteBuffer;

/** Single USB producer, single decoder. At most one unread frame (JPEG or Turbo UYVY), no FIFO latency. */
final class LiveFrames {
    record Packet(
            LiveViewBuffer owner,
            JpegSlice jpeg,
            TurboBridgeProtocol.FrameSlice turbo,
            long requested,
            long received) {
        Packet(LiveViewBuffer owner, JpegSlice jpeg, long requested, long received) {
            this(owner, jpeg, null, requested, received);
        }

        static Packet ofTurbo(LiveViewBuffer owner, TurboBridgeProtocol.FrameSlice turbo, long requested, long received) {
            return new Packet(owner, null, turbo, requested, received);
        }

        boolean isTurbo() { return turbo != null; }

        int payloadBytes() {
            return turbo != null ? turbo.pixelLength() : (jpeg != null ? jpeg.length() : 0);
        }

        boolean repeats(Packet previous) {
            if (previous == null || received - previous.received >= 200_000_000L) return false;
            if (turbo != null || previous.turbo != null) {
                if (turbo == null || previous.turbo == null) return false;
                return turbo.header().moniSeq() != 0
                        && turbo.header().moniSeq() == previous.turbo.header().moniSeq();
            }
            JpegSlice old = previous.jpeg;
            if (jpeg.length() != old.length()) return false;
            return ByteBuffer.wrap(jpeg.data(),jpeg.offset(),jpeg.length()).equals(
                    ByteBuffer.wrap(old.data(),old.offset(),old.length()));
        }
    }
    private final ArrayDeque<LiveViewBuffer> free = new ArrayDeque<>(4);
    private Packet pending;
    private boolean closed;
    private int replaced;

    LiveFrames() {
        for (int i=0; i<4; i++) free.add(new LiveViewBuffer());
    }

    synchronized LiveViewBuffer acquire() {
        // At most three buffers are unavailable (previous JPEG, decoding, pending).
        return free.removeFirst();
    }

    synchronized void release(LiveViewBuffer buffer) { free.addLast(buffer); }

    synchronized void publish(Packet next) {
        if (closed) {
            release(next.owner());
            return;
        }
        if (pending != null) {
            release(pending.owner());
            replaced++;
        }
        pending = next;
        notifyAll();
    }

    synchronized Packet take() throws InterruptedException {
        while (!closed && pending == null) wait();
        Packet p = pending;
        pending = null;
        return p;
    }

    synchronized int replaced() { return replaced; }

    synchronized void close() {
        closed = true;
        if (pending != null) release(pending.owner());
        pending = null;
        notifyAll();
    }
}
