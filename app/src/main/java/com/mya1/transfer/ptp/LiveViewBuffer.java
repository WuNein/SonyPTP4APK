package com.mya1.transfer.ptp;

import java.io.ByteArrayOutputStream;

/** Owned by the USB reader, then handed off exclusively to one decoder. */
public final class LiveViewBuffer extends ByteArrayOutputStream {
    static final int HEADER = 12;
    public LiveViewBuffer() { super(600 * 1024); }

    // The USB reader fills this array directly, including the PTP header.
    byte[] firstChunk() { return buf; }
    void acceptFirstChunk(int payloadBytes) {
        if (payloadBytes < 0 || payloadBytes > buf.length - HEADER) throw new IllegalArgumentException();
        count = HEADER + payloadBytes;
    }
    public SonyRemoteControl.JpegSlice jpeg() {
        return SonyRemoteControl.findJpeg(buf, HEADER, count - HEADER);
    }
    public TurboBridgeProtocol.FrameSlice turboFrame() {
        return TurboBridgeProtocol.parseFrame(buf, HEADER, count - HEADER);
    }
}
