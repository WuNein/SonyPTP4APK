package com.mya1.transfer.export;

import org.junit.Test;
import java.nio.ByteBuffer;
import java.io.IOException;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertTrue;

public final class Heic10BitTranscoderTest {

    @Test public void writesSingleExifSignatureAndPreservesTiff() throws IOException {
        byte[] sony = {0,0,0,6, 69,120,105,102,0,0, 73,73,42,0,8,0,0,0,1,2};
        ByteBuffer input = Heic10BitTranscoder.muxerExif(sony);
        assertEquals(ByteBuffer.wrap(sony, 4, sony.length - 4), input);
        byte[] bare = {0,0,0,0, 77,77,0,42,0,0,0,8};
        assertEquals(0x4d4d002a, Heic10BitTranscoder.muxerExif(bare).getInt(6));
    }

    @Test(expected = IOException.class) public void rejectsBadTiffOffset() throws IOException {
        Heic10BitTranscoder.muxerExif(new byte[]{127,-1,-1,-1,0,0,0,0,0,0,0,0});
    }

    @Test
    public void parsesSonyNclxColorBox() {
        // Real bytes captured from Sony A1 ILCE-1 DSC03240.HIF
        byte[] sample = new byte[]{
                0x00, 0x00, 0x00, 0x13,
                'c', 'o', 'l', 'r',
                'n', 'c', 'l', 'x',
                0x00, 0x01, // BT.709 primaries
                0x00, 0x0d, // sRGB transfer
                0x00, 0x05, // BT.470BG matrix
                (byte) 0x80 // full range
        };
        Heic10BitTranscoder.NclxColorInfo info = Heic10BitTranscoder.parseNclx(sample);
        assertNotNull(info);
        assertEquals(1, info.primaries);
        assertEquals(13, info.transfer);
        assertEquals(5, info.matrix);
        assertTrue(info.fullRange);
    }

    @Test
    public void convertsHalfFloatTo10BitAccurately() {
        // 0.0f -> 0
        assertEquals(0, Heic10BitTranscoder.halfBitsTo10Bit(0x0000, false));
        // 0.5f (0x3800) -> 512
        assertEquals(512, Heic10BitTranscoder.halfBitsTo10Bit(0x3800, false));
        // 1.0f (0x3C00) -> 1023
        assertEquals(1023, Heic10BitTranscoder.halfBitsTo10Bit(0x3C00, false));
        // 0.5f linear -> ~0.7353 sRGB -> ~752
        int srgbMid = Heic10BitTranscoder.halfBitsTo10Bit(0x3800, true);
        assertTrue("Expected ~752, got " + srgbMid, srgbMid >= 748 && srgbMid <= 756);
    }

    @Test
    public void p010ViewsRespectInterleavedOffsetsAndPadding() throws IOException {
        ByteBuffer data = ByteBuffer.allocate(20);
        ByteBuffer u = Heic10BitTranscoder.planeView(data, 12, 4, 2, true);
        data.position(2);
        ByteBuffer v = Heic10BitTranscoder.planeView(data, 12, 4, 2, true);
        u.putShort(16, (short)(512 << 6));
        v.putShort(16, (short)(1023 << 6));
        assertEquals(0, data.get(16));
        assertEquals(128, data.get(17) & 255);
        assertEquals(192, data.get(18) & 255);
        assertEquals(255, data.get(19) & 255);
    }

    @Test(expected = IOException.class)
    public void rejectsEightBitStrideForP010() throws IOException {
        Heic10BitTranscoder.planeView(ByteBuffer.allocate(16), 4, 1, 2, true);
    }

    @Test(expected = IOException.class)
    public void rejectsTruncatedChroma() throws IOException {
        Heic10BitTranscoder.planeView(ByteBuffer.allocate(17), 12, 4, 2, true);
    }
}
