package com.mya1.transfer.export;

import java.io.IOException;
import java.nio.ByteBuffer;
import org.junit.Test;
import static org.junit.Assert.*;

public class SonyGridDecoderTest {
    private byte[] header() {
        ByteBuffer b = ByteBuffer.allocate(2121);
        b.putInt(8, 0x68656978).putInt(36, 0x53484946);
        b.putInt(89, 0x7069746d).putShort(97, (short)10);
        b.putInt(465, 0x64696d67).putInt(469, 0x000a0009);
        b.putInt(581, 0x69726f74);
        b.putInt(970, 0x69737065).putInt(978, 2880).putInt(982, 1920);
        b.putInt(1853, 0x69646174).putInt(1857, 0x202).putInt(1861, 0x21c01680);
        b.putInt(1869, 0x696c6f63).putInt(1873, 0x01000000).putInt(1877, 0x4400000f);
        for (int i = 0; i < 9; i++) {
            b.putShort(473 + i * 2, (short)(i + 1));
            int entry = 1945 + 16 * i;
            b.putShort(entry, (short)(i + 1)).putShort(entry + 6, (short)1);
            b.putInt(entry + 8, 4096 + 100 * i).putInt(entry + 12, 100);
        }
        return b.array();
    }

    @Test public void orderedExtentsOnly() {
        byte[] data = header();
        assertArrayEquals(new long[]{4896, 100}, SonyGridDecoder.grid(data, 4996)[8]);
        assertNull(SonyGridDecoder.grid(data, 4995));
        data[585] = 1;
        assertNull(SonyGridDecoder.grid(data, 4996));
        data[585] = 0;
        data[474] = 2;
        assertNull(SonyGridDecoder.grid(data, 4996));
    }

    @Test public void convertsLengthsWithoutTouchingPayload() throws IOException {
        ByteBuffer data = ByteBuffer.wrap(new byte[]{0,0,0,2,64,1,0,0,0,3,66,1,2});
        SonyGridDecoder.annexB(data);
        assertArrayEquals(new byte[]{0,0,0,1,64,1,0,0,0,1,66,1,2}, data.array());
    }

    @Test(expected = IOException.class) public void rejectsOversizedNal() throws IOException {
        SonyGridDecoder.annexB(ByteBuffer.wrap(new byte[]{0,0,0,7,64,1}));
    }

    @Test public void matchesFullRangeRounding() {
        ByteBuffer source = ByteBuffer.allocate(2880 * 1920 * 3).order(java.nio.ByteOrder.LITTLE_ENDIAN);
        source.putShort(0, (short)(435 << 6));
        source.putShort(2880 * 1920 * 2, (short)((512 - 59) << 6));
        source.putShort(2880 * 1920 * 2 + 2, (short)((512 + 35) << 6));
        int[] tile = new int[512 * 512];
        SonyGridDecoder.unpack(source, 0, 0, tile);
        assertEquals(480 | (432 << 10) | (329 << 20), tile[0]);
    }
}
