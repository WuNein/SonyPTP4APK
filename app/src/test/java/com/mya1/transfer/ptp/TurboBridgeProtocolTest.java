package com.mya1.transfer.ptp;

import org.junit.Test;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;

import static org.junit.Assert.*;

public class TurboBridgeProtocolTest {

    @Test
    public void parseHeaderAndFrameRoundTrip() {
        int w = 320, h = 213, stride = 320;
        int pixBytes = h * stride * 2;
        byte[] buf = new byte[12 + TurboBridgeProtocol.HEADER_BYTES + pixBytes];
        ByteBuffer b = ByteBuffer.wrap(buf, 12, TurboBridgeProtocol.HEADER_BYTES).order(ByteOrder.LITTLE_ENDIAN);
        b.putInt(TurboBridgeProtocol.FRAME_MAGIC);
        b.putShort((short) TurboBridgeProtocol.PROTO_VERSION);
        b.putShort((short) TurboBridgeProtocol.MODE_L1);
        b.putInt(TurboBridgeProtocol.SF_DMA_READY | TurboBridgeProtocol.SF_CP_P1_READY
                | TurboBridgeProtocol.SF_FRAME_OK | TurboBridgeProtocol.SF_RT_ACTIVE);
        b.putInt(12345);
        b.putLong(0x0000123456789ABCL);
        b.putShort((short) w);
        b.putShort((short) h);
        b.putShort((short) stride);
        b.putShort((short) 1);
        b.putInt(pixBytes);
        b.putInt(777);
        b.putInt(0x104);
        b.putShort((short) 320);
        b.putShort((short) 213);
        b.putShort((short) 80);
        b.putShort((short) 90);
        b.putShort((short) 11);
        b.putShort((short) 22);
        b.putShort((short) 33);
        b.putShort((short) 0x0203);
        b.putInt(1);

        TurboBridgeProtocol.FrameSlice slice =
                TurboBridgeProtocol.parseFrame(buf, 12, TurboBridgeProtocol.HEADER_BYTES + pixBytes);
        assertNotNull(slice);
        TurboBridgeProtocol.FrameHeader hdr = slice.header();
        assertTrue(hdr.isCpReady());
        assertTrue(hdr.hasFrame());
        assertTrue(hdr.isRtActive());
        assertEquals(12345, hdr.moniSeq());
        assertEquals(0x0000123456789ABCL, hdr.captureTick());
        assertEquals(w, hdr.width());
        assertEquals(h, hdr.height());
        assertEquals(777, hdr.rtGen());
        assertEquals(0x104, hdr.rtStockId());
        assertEquals(12 + TurboBridgeProtocol.HEADER_BYTES, slice.pixelOffset());
        assertEquals(pixBytes, slice.pixelLength());
    }

    @Test
    public void encodeAfProposalSatisfiesCpInvariants() {
        byte[] raw = TurboBridgeProtocol.encodeAfProposal(
                true, true, true,
                4200, 999_000_000L,
                0.5f, 0.5f, 0.15f, 0.20f,
                910, TurboBridgeProtocol.TGT_HEAD, TurboBridgeProtocol.CLS_BIRD,
                1.5f, -0.5f,
                640, 426, 320, 213,
                4100, 0x280, 99);
        assertEquals(TurboBridgeProtocol.AF_PAYLOAD_BYTES, raw.length);

        ByteBuffer b = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN);
        assertEquals(TurboBridgeProtocol.AF_MAGIC, b.getInt());
        assertEquals(TurboBridgeProtocol.PROTO_VERSION, b.getShort() & 0xFFFF);
        int flags = b.getShort() & 0xFFFF;
        assertEquals(TurboBridgeProtocol.AF_FL_ACTIVE | TurboBridgeProtocol.AF_FL_OVERRIDE
                | TurboBridgeProtocol.AF_FL_ALLOW_RT | TurboBridgeProtocol.AF_FL_ALLOW_WIDE, flags);
        assertEquals(4200, b.getInt());
        assertEquals(999_000_000L, b.getLong());
        int x0 = b.getShort() & 0xFFFF;
        int y0 = b.getShort() & 0xFFFF;
        int x1 = b.getShort() & 0xFFFF;
        int y1 = b.getShort() & 0xFFFF;
        int cx = b.getShort() & 0xFFFF;
        int cy = b.getShort() & 0xFFFF;
        assertTrue(x0 < x1 && x1 < 640);
        assertTrue(y0 < y1 && y1 < 426);
        assertEquals((x0 + x1) / 2, cx);
        assertEquals((y0 + y1) / 2, cy);
        assertEquals(910, b.getShort() & 0xFFFF);
        assertEquals(TurboBridgeProtocol.TGT_HEAD, b.getShort() & 0xFFFF);
        assertEquals(TurboBridgeProtocol.CLS_BIRD, b.getShort() & 0xFFFF);
        assertEquals(8, b.get());  // 1.5 * 640 / 120 = 8
        assertEquals(-2, b.get()); // -0.5 * 426 / 120 = -1.775 -> -2
        assertEquals(640, b.getShort() & 0xFFFF);
        assertEquals(426, b.getShort() & 0xFFFF);
        assertEquals(320, b.getShort() & 0xFFFF);
        assertEquals(213, b.getShort() & 0xFFFF);
        assertEquals(4100, b.getInt());
        assertEquals(0x280, b.getInt());
        assertEquals(99, b.getInt());
    }

    @Test
    public void encodeClearProposalSetsZeroFlags() {
        byte[] raw = TurboBridgeProtocol.encodeClearProposal();
        assertEquals(64, raw.length);
        ByteBuffer b = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN);
        assertEquals(TurboBridgeProtocol.AF_MAGIC, b.getInt());
        assertEquals(TurboBridgeProtocol.PROTO_VERSION, b.getShort() & 0xFFFF);
        assertEquals(0, b.getShort() & 0xFFFF);
    }

    @Test
    public void packPiggybackGetParamsEncodesCoordsAndSkipDup() {
        long[] p = TurboBridgeProtocol.packPiggybackGetParams(
                TurboBridgeProtocol.MODE_L0 | TurboBridgeProtocol.MODE_FLAG_SKIP_DUP,
                1234, 0.5f, 0.25f, 1.5f, -0.5f, 640, 426, 7);
        assertEquals(5, p.length);
        assertEquals(0x102L, p[0]);
        assertEquals(1234L, p[1]);
        int cx = (int) (p[2] & 0xFFFFL);
        int cy = (int) ((p[2] >>> 16) & 0xFFFFL);
        assertTrue(Math.abs(cx - 320) <= 1);
        assertTrue(Math.abs(cy - 106) <= 1);
        int flags = (int) (p[4] & 0xFFL);
        assertEquals(TurboBridgeProtocol.AF_FL_ACTIVE | TurboBridgeProtocol.AF_FL_OVERRIDE
                | TurboBridgeProtocol.AF_FL_ALLOW_RT | TurboBridgeProtocol.AF_FL_ALLOW_WIDE, flags);
        byte sx = (byte) ((p[4] >>> 8) & 0xFFL);
        byte sy = (byte) ((p[4] >>> 16) & 0xFFL);
        assertEquals(8, sx);
        assertEquals(-2, sy);
    }
}
