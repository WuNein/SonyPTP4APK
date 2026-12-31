package com.mya1.transfer.ptp;

import org.junit.Test;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import static org.junit.Assert.*;

public class LiveViewBufferTest {
    private final LiveViewBuffer buffer = new LiveViewBuffer();

    @Test public void readsAtPtpOffsetWithoutCopyAndDoesNotSeeStaleData() {
        byte[] raw = buffer.firstChunk();
        ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN).putInt(12,32).putInt(16,101);
        raw[44]=(byte)255;
        raw[45]=(byte)216;
        raw[46]=(byte)255;
        buffer.acceptFirstChunk(133);
        var slice=buffer.jpeg();
        assertSame(raw,slice.data());
        assertEquals(44,slice.offset());
        assertEquals(101,slice.length());
        buffer.reset();
        buffer.acceptFirstChunk(31);
        assertNull(buffer.jpeg());
    }

    @Test public void headerOnlyFirstReadAndLargeSplitFrame() {
        buffer.acceptFirstChunk(0);
        byte[] payload = new byte[300_000];
        payload[0]=(byte)255;
        payload[1]=(byte)216;
        buffer.write(payload,0,100);
        buffer.write(payload,100,payload.length-100);
        var slice=buffer.jpeg();
        assertEquals(12,slice.offset());
        assertEquals(payload.length,slice.length());
        assertArrayEquals(payload,Arrays.copyOfRange(slice.data(),slice.offset(),slice.offset()+slice.length()));
    }

    @Test public void bogusOffsetCannotOverflowAndFallbackStopsAtEndMarker() {
        byte[] raw = buffer.firstChunk();
        ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN).putInt(12,Integer.MAX_VALUE).putInt(16,1000);
        buffer.acceptFirstChunk(128);
        assertNull(buffer.jpeg());
        raw[31]=(byte)255; raw[32]=(byte)216; raw[33]=(byte)255;
        raw[95]=(byte)255; raw[96]=(byte)217;
        assertEquals(31,buffer.jpeg().offset());
        assertEquals(66,buffer.jpeg().length());
    }
}
