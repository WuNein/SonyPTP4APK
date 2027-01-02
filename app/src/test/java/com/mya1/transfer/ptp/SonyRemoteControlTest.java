package com.mya1.transfer.ptp;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertTrue;

import org.junit.Test;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;

public final class SonyRemoteControlTest {

    @Test public void spotOnlyMovesThePointAndWideModesKeepRemoteTouch() {
        for (int tracking : new int[]{0, 0x200}) {
            for (int area = 1; area <= 7; area++) {
                assertEquals(area <= 3 ? 0xD2E4 : 0xD2DC,
                        SonyRemoteControl.touchControl(tracking | area));
            }
        }
        assertEquals(0xD2DC, SonyRemoteControl.touchControl(0));
    }

    @Test
    public void formatsSonyExposureValuesCleanly() {
        assertEquals("F1.4", SonyRemoteControl.formatAperture(140));
        assertEquals("F2.8", SonyRemoteControl.formatAperture(280));
        assertEquals("F11", SonyRemoteControl.formatAperture(1100));

        assertEquals("1/4000", SonyRemoteControl.formatShutter((1L << 16) | 4000L));
        assertEquals("1/250", SonyRemoteControl.formatShutter((1L << 16) | 250L));
        assertEquals("2\"", SonyRemoteControl.formatShutter((20L << 16) | 10L));
        assertEquals("BULB", SonyRemoteControl.formatShutter(0L));

        assertEquals("ISO AUTO", SonyRemoteControl.formatIso(0x00FFFFFFL));
        assertEquals("ISO 800", SonyRemoteControl.formatIso(800L));
        assertEquals("+0.7 EV", SonyRemoteControl.formatEv(700));
        assertEquals("-1.0 EV", SonyRemoteControl.formatEv(-1000));
        assertEquals("0.0 EV", SonyRemoteControl.formatEv(0));
        assertEquals("AF-C", SonyRemoteControl.formatFocusMode(0x0003));
        assertEquals("点 M", SonyRemoteControl.formatFocusArea(0x0102));
        long center = SonyRemoteControl.packTouchCoordinates(0.5f, 0.5f);
        assertEquals(320, (int) ((center >>> 16) & 0xFFFFL));
        assertEquals(240, (int) (center & 0xFFFFL));
    }

    @Test
    public void extractsLiveViewJpegWithSonyHeader() {
        byte[] fakeJpeg = new byte[128];
        fakeJpeg[0] = (byte) 0xFF;
        fakeJpeg[1] = (byte) 0xD8;
        fakeJpeg[2] = (byte) 0xFF;
        fakeJpeg[126] = (byte) 0xFF;
        fakeJpeg[127] = (byte) 0xD9;

        ByteBuffer buf = ByteBuffer.allocate(8 + fakeJpeg.length).order(ByteOrder.LITTLE_ENDIAN);
        buf.putInt(8);
        buf.putInt(fakeJpeg.length);
        buf.put(fakeJpeg);

        byte[] extracted = SonyRemoteControl.extractLiveViewJpeg(buf.array());
        assertNotNull(extracted);
        assertArrayEquals(fakeJpeg, extracted);
    }

    @Test
    public void parsesExtPropsWithSecondaryEnumList() {
        ByteBuffer buf = ByteBuffer.allocate(256).order(ByteOrder.LITTLE_ENDIAN);
        buf.putInt(1); // count
        buf.putInt(0); // reserved
        // Property: F-Number (0x5007), UINT16, writable=1, enabled=1
        buf.putShort((short) SonyRemoteControl.PROP_F_NUMBER);
        buf.putShort((short) SonyRemoteControl.DTC_UINT16);
        buf.put((byte) 1); // writable
        buf.put((byte) 1); // enabled
        buf.putShort((short) 280); // factory default
        buf.putShort((short) 280); // current = F2.8
        buf.put((byte) 2); // formFlag = enum
        // Primary enum: 2 items (140, 280)
        buf.putShort((short) 2);
        buf.putShort((short) 140);
        buf.putShort((short) 280);
        // Sony Mode 3 secondary enum: 3 items (140, 200, 280)
        buf.putShort((short) 3);
        buf.putShort((short) 140);
        buf.putShort((short) 200);
        buf.putShort((short) 280);

        byte[] raw = new byte[buf.position()];
        buf.flip();
        buf.get(raw);

        SonyRemoteControl.CameraHud hud = SonyRemoteControl.parseAllExtProps(raw);
        assertEquals("F2.8", hud.apertureText());
        SonyRemoteControl.ExtProp prop = hud.get(SonyRemoteControl.PROP_F_NUMBER);
        assertNotNull(prop);
        assertTrue(prop.isAdjustable());
        assertEquals(3, prop.enumValues.size());
        assertEquals(200L, (long) prop.enumValues.get(1));
    }
}
