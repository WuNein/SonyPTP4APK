package com.mya1.transfer.ptp;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/**
 * Wire codec for the ILCE-1 4.00 pure-RAM A1PLUGIN.SO PC Remote USB 3.2 PTP Turbo Bridge:
 *   - 0x92F0 (MYA1_GET_HMONI, TX Cam->Host): 64-byte FrameHeader + raw L1/L0 UYVY via sen_dma
 *   - 0x92F1 (MYA1_SET_AF,    RX Host->Cam): 64-byte AfProposal -> CP Page 1 (120 Hz AF + RT)
 *
 * Byte-for-byte mirror of Sony-A1-Plugin/src/unified/ap/unified_ptp_turbo.h.
 */
public final class TurboBridgeProtocol {
    public static final int OP_GET_HMONI = 0x92F0;
    public static final int OP_SET_AF = 0x92F1;

    public static final int FRAME_MAGIC = 0x5431414D; // "MA1T"
    public static final int AF_MAGIC = 0x4131414D;    // "MA1A"
    public static final int PROTO_VERSION = 1;
    public static final int HEADER_BYTES = 64;
    public static final int AF_PAYLOAD_BYTES = 64;

    public static final int MODE_PROBE = 0;
    public static final int MODE_L1 = 1; // 320x213 UYVY (~136 KB)
    public static final int MODE_L0 = 2; // 640x426 UYVY (~545 KB)
    public static final int MODE_FLAG_SKIP_DUP = 0x100;

    // FrameHeader.statusFlags
    public static final int SF_DMA_READY = 1 << 0;
    public static final int SF_CP_P1_READY = 1 << 1;
    public static final int SF_FRAME_OK = 1 << 2;
    public static final int SF_IS_MOVIE = 1 << 3;
    public static final int SF_RT_AREA_MODE = 1 << 4;
    public static final int SF_RT_ACTIVE = 1 << 5;
    public static final int SF_AF_IN_FOCUS = 1 << 6;
    public static final int SF_S1_OR_S2 = 1 << 7;
    public static final int SF_DUP = 1 << 8;
    public static final int SF_H10_ARMED = 1 << 9;

    // AfProposal.flags
    public static final int AF_FL_ACTIVE = 1 << 0;
    public static final int AF_FL_OVERRIDE = 1 << 1;
    public static final int AF_FL_ALLOW_RT = 1 << 2;
    public static final int AF_FL_ALLOW_WIDE = 1 << 3;

    // AfProposal.afKind & classId (matches p1_step3_abi.h)
    public static final int TGT_L0_EYE = 1;
    public static final int TGT_HEAD = 2;
    public static final int TGT_BODY = 3;

    public static final int CLS_BIRD = 1;
    public static final int CLS_ANIMAL = 2;
    public static final int CLS_HUMAN = 7;

    private TurboBridgeProtocol() {}

    public record FrameHeader(
            int version,
            int mode,
            int statusFlags,
            int moniSeq,
            long captureTick,
            int width,
            int height,
            int stridePixels,
            int pixfmt,
            int dataBytes,
            int rtGen,
            int rtStockId,
            int rtRawX,
            int rtRawY,
            int rtRawW,
            int rtRawH,
            int afR2Inj,
            int afHuInj,
            int rtAfInj,
            int focusInfo,
            int camOrient
    ) {
        public boolean isCpReady() {
            return (statusFlags & (SF_DMA_READY | SF_CP_P1_READY)) == (SF_DMA_READY | SF_CP_P1_READY);
        }

        public boolean hasFrame() {
            return (statusFlags & SF_FRAME_OK) != 0 && width > 0 && height > 0 && dataBytes > 0;
        }

        public boolean isMovie() { return (statusFlags & SF_IS_MOVIE) != 0; }
        public boolean isRtAreaMode() { return (statusFlags & SF_RT_AREA_MODE) != 0; }
        public boolean isRtActive() { return (statusFlags & SF_RT_ACTIVE) != 0; }
        public boolean isAfInFocus() { return (statusFlags & SF_AF_IN_FOCUS) != 0; }
        public boolean isS1OrS2() { return (statusFlags & SF_S1_OR_S2) != 0; }
        public boolean isDup() { return (statusFlags & SF_DUP) != 0; }
        public boolean isH10Armed() { return (statusFlags & SF_H10_ARMED) != 0; }
        public int orientOnly() { return camOrient & 3; }
        public boolean zeroCopyDma() { return ((camOrient >>> 2) & 1) != 0; }
        public int camBufCapKb() { return ((camOrient >>> 4) & 0xFFF) * 4; }
        public int camLastDmaUs() { return (camOrient >>> 16) & 0xFFFF; }
    }

    /** Borrowed zero-copy slice inside a LiveViewBuffer. Valid until buffer release. */
    public record FrameSlice(FrameHeader header, byte[] data, int pixelOffset, int pixelLength) {}

    public record AfAck(int appliedMode, int cpDiagWord) {
        public int cpInjectedCount() { return cpDiagWord & 0xFFFF; }
        public boolean rtActive() { return (cpDiagWord & (1 << 16)) != 0; }
        public boolean rtAreaMode() { return (cpDiagWord & (1 << 17)) != 0; }
    }

    public static FrameHeader parseHeader(byte[] data, int offset, int length) {
        if (data == null || offset < 0 || length < HEADER_BYTES || offset > data.length - length) {
            return null;
        }
        ByteBuffer b = ByteBuffer.wrap(data, offset, HEADER_BYTES).order(ByteOrder.LITTLE_ENDIAN);
        int magic = b.getInt();
        if (magic != FRAME_MAGIC) return null;
        int version = b.getShort() & 0xFFFF;
        if (version != PROTO_VERSION) return null;
        int mode = b.getShort() & 0xFFFF;
        int statusFlags = b.getInt();
        int moniSeq = b.getInt();
        long captureTick = b.getLong();
        int width = b.getShort() & 0xFFFF;
        int height = b.getShort() & 0xFFFF;
        int stride = b.getShort() & 0xFFFF;
        int pixfmt = b.getShort() & 0xFFFF;
        int dataBytes = b.getInt();
        int rtGen = b.getInt();
        int rtStockId = b.getInt();
        int rtRawX = b.getShort() & 0xFFFF;
        int rtRawY = b.getShort() & 0xFFFF;
        int rtRawW = b.getShort() & 0xFFFF;
        int rtRawH = b.getShort() & 0xFFFF;
        int afR2Inj = b.getShort() & 0xFFFF;
        int afHuInj = b.getShort() & 0xFFFF;
        int rtAfInj = b.getShort() & 0xFFFF;
        int focusInfo = b.getShort() & 0xFFFF;
        int camOrient = b.getInt();
        return new FrameHeader(
                version, mode, statusFlags, moniSeq, captureTick,
                width, height, stride, pixfmt, dataBytes,
                rtGen, rtStockId, rtRawX, rtRawY, rtRawW, rtRawH,
                afR2Inj, afHuInj, rtAfInj, focusInfo, camOrient);
    }

    public static FrameSlice parseFrame(byte[] data, int offset, int length) {
        FrameHeader hdr = parseHeader(data, offset, length);
        if (hdr == null) return null;
        int hdrSpan = (hdr.pixfmt() == 2 && hdr.dataBytes() > 0) ? 116 : HEADER_BYTES;
        if (length < hdrSpan) return null;
        int pixOff = offset + hdrSpan;
        int avail = length - hdrSpan;
        int pixLen = hdr.dataBytes();
        if (pixLen < 0 || pixLen > avail) return null;
        if (hdr.hasFrame()) {
            int minBytes = hdr.height() * Math.max(hdr.width(), hdr.stridePixels()) * 2;
            if (pixLen < minBytes || (hdr.pixfmt() != 1 && hdr.pixfmt() != 2)) return null;
        }
        return new FrameSlice(hdr, data, pixOff, pixLen);
    }

    public static byte[] encodeClearProposal() {
        ByteBuffer b = ByteBuffer.allocate(AF_PAYLOAD_BYTES).order(ByteOrder.LITTLE_ENDIAN);
        b.putInt(AF_MAGIC);
        b.putShort((short) PROTO_VERSION);
        b.putShort((short) 0); // flags = 0 -> clear CP proposal
        return b.array();
    }

    /**
     * Encodes a 64-byte MyA1AfProposal in L0 coordinates (640x426 for 3:2 still, 640x360 for 16:9).
     * Guarantees exact CP Page 1 H3-H6 & H8-H9 geometric invariants:
     *   0 <= x0 < x1 < refL0W, 0 <= y0 < y1 < refL0H, cx == (x0+x1)/2, cy == (y0+y1)/2.
     */
    public static byte[] encodeAfProposal(
            boolean overrideStock,
            boolean allowRt,
            boolean allowWide,
            int moniSeq,
            long captureTick,
            float normX,
            float normY,
            float boxNormW,
            float boxNormH,
            int score,
            int afKind,
            int classId,
            float velNormXPerSec,
            float velNormYPerSec,
            int refL0W,
            int refL0H,
            int refL1W,
            int refL1H,
            int rtGen,
            int rtStockId,
            int trackId) {
        int l0w = refL0W >= 320 ? refL0W : 640;
        int l0h = refL0H >= 240 ? refL0H : 426;
        int l1w = refL1W >= 160 ? refL1W : (l0w / 2);
        int l1h = refL1H >= 120 ? refL1H : (l0h / 2);

        float nx = clamp01(normX);
        float ny = clamp01(normY);
        float bw = Math.max(0.04f, Math.min(0.60f, boxNormW > 0f ? boxNormW : 0.10f));
        float bh = Math.max(0.04f, Math.min(0.60f, boxNormH > 0f ? boxNormH : 0.12f));

        int halfW = Math.max(6, Math.round(bw * l0w * 0.5f));
        int halfH = Math.max(6, Math.round(bh * l0h * 0.5f));
        int cx = clampInt(Math.round(nx * (l0w - 1)), 1, l0w - 2);
        int cy = clampInt(Math.round(ny * (l0h - 1)), 1, l0h - 2);

        int x0 = clampInt(cx - halfW, 0, l0w - 3);
        int x1 = clampInt(cx + halfW, x0 + 2, l0w - 1);
        int y0 = clampInt(cy - halfH, 0, l0h - 3);
        int y1 = clampInt(cy + halfH, y0 + 2, l0h - 1);
        // Exact midpoint invariant required by CP H8/H9 RT engine
        cx = (x0 + x1) >>> 1;
        cy = (y0 + y1) >>> 1;

        int stepX = clampInt(Math.round(velNormXPerSec * l0w / 120f), -14, 14);
        int stepY = clampInt(Math.round(velNormYPerSec * l0h / 120f), -14, 14);

        int flags = AF_FL_ACTIVE
                | (overrideStock ? AF_FL_OVERRIDE : 0)
                | (allowRt ? AF_FL_ALLOW_RT : 0)
                | (allowWide ? AF_FL_ALLOW_WIDE : 0);

        ByteBuffer b = ByteBuffer.allocate(AF_PAYLOAD_BYTES).order(ByteOrder.LITTLE_ENDIAN);
        b.putInt(AF_MAGIC);                              // +00
        b.putShort((short) PROTO_VERSION);               // +04
        b.putShort((short) flags);                       // +06
        b.putInt(moniSeq);                               // +08
        b.putLong(captureTick);                          // +12
        b.putShort((short) x0);                          // +20
        b.putShort((short) y0);                          // +22
        b.putShort((short) x1);                          // +24
        b.putShort((short) y1);                          // +26
        b.putShort((short) cx);                          // +28
        b.putShort((short) cy);                          // +30
        b.putShort((short) clampInt(score, 350, 1000));  // +32
        b.putShort((short) clampInt(afKind, 1, 3));      // +34
        b.putShort((short) clampInt(classId, 1, 7));     // +36
        b.put((byte) stepX);                             // +38
        b.put((byte) stepY);                             // +39
        b.putShort((short) l0w);                         // +40
        b.putShort((short) l0h);                         // +42
        b.putShort((short) l1w);                         // +44
        b.putShort((short) l1h);                         // +46
        b.putInt(rtGen);                                 // +48
        b.putInt(rtStockId);                             // +52
        b.putInt(trackId != 0 ? trackId : 1);            // +56
        b.putInt(0);                                     // +60
        return b.array();
    }

    /**
     * Packs 5 PTP command params for zero-overhead piggybacked AF inside 0x92F0 (MYA1_GET_HMONI):
     *   p0 = mode | flags, p1 = lastSeq,
     *   p2 = (cx & 0xFFFF) | (cy << 16),
     *   p3 = (bw & 0xFFFF) | (bh << 16),
     *   p4 = afFlags | ((stepX & 0xFF) << 8) | ((stepY & 0xFF) << 16) | ((trackId & 0xFF) << 24).
     */
    public static long[] packPiggybackGetParams(
            int modeWithFlags,
            int lastSeq,
            float normX,
            float normY,
            float velNormXPerSec,
            float velNormYPerSec,
            int refL0W,
            int refL0H,
            int trackId) {
        return packPiggybackGetParams(
                modeWithFlags, lastSeq, normX, normY, 0.12f, 0.14f,
                velNormXPerSec, velNormYPerSec, refL0W, refL0H, trackId);
    }

    public static long[] packPiggybackGetParams(
            int modeWithFlags,
            int lastSeq,
            float normX,
            float normY,
            float boxNormW,
            float boxNormH,
            float velNormXPerSec,
            float velNormYPerSec,
            int refL0W,
            int refL0H,
            int trackId) {
        int l0w = refL0W >= 320 ? refL0W : 640;
        int l0h = refL0H >= 240 ? refL0H : 426;
        int cx = clampInt(Math.round(clamp01(normX) * (l0w - 1)), 1, l0w - 2);
        int cy = clampInt(Math.round(clamp01(normY) * (l0h - 1)), 1, l0h - 2);
        float nbw = Math.max(0.04f, Math.min(0.65f, boxNormW > 0f ? boxNormW : 0.12f));
        float nbh = Math.max(0.04f, Math.min(0.65f, boxNormH > 0f ? boxNormH : 0.14f));
        int bw = Math.max(20, Math.round(nbw * l0w));
        int bh = Math.max(20, Math.round(nbh * l0h));
        int stepX = clampInt(Math.round(velNormXPerSec * l0w / 120f), -14, 14) & 0xFF;
        int stepY = clampInt(Math.round(velNormYPerSec * l0h / 120f), -14, 14) & 0xFF;
        int flags = AF_FL_ACTIVE | AF_FL_OVERRIDE | AF_FL_ALLOW_RT | AF_FL_ALLOW_WIDE;
        int tid = (trackId & 0xFF) | 1;
        long p2 = (cx & 0xFFFFL) | ((cy & 0xFFFFL) << 16);
        long p3 = (bw & 0xFFFFL) | ((bh & 0xFFFFL) << 16);
        long p4 = (flags & 0xFFL) | (((long) stepX) << 8) | (((long) stepY) << 16) | (((long) tid) << 24);
        return new long[]{
                modeWithFlags & 0xFFFFFFFFL,
                lastSeq & 0xFFFFFFFFL,
                p2, p3, p4
        };
    }

    private static float clamp01(float v) {
        return v < 0f ? 0f : (v > 1f ? 1f : v);
    }

    private static int clampInt(int v, int lo, int hi) {
        return v < lo ? lo : (v > hi ? hi : v);
    }
}
