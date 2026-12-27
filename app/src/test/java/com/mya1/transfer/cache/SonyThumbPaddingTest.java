package com.mya1.transfer.cache;

import org.junit.Test;
import static org.junit.Assert.*;

public class SonyThumbPaddingTest {
    @Test public void requiresSonyBrandInsideFtyp() {
        byte[] data = new byte[]{0,0,0,20,'f','t','y','p','h','e','i','x',0,0,0,0,'S','H','I','F'};
        assertTrue(SonyThumbPadding.isSonyHif(data));
        data[3] = 16;
        assertFalse(SonyThumbPadding.isSonyHif(data));
    }

    @Test public void requiresDistinctBoundaryAndUniformTail() {
        int[] tail = new int[320 * 37];
        java.util.Arrays.fill(tail, 0xff101010);
        assertFalse(SonyThumbPadding.hasPadding(tail));
        java.util.Arrays.fill(tail, 0, 320, 0xff080808);
        java.util.Arrays.fill(tail, 320, 480, 0xff1e1e1e);
        assertTrue(SonyThumbPadding.hasPadding(tail));
        java.util.Arrays.fill(tail, 320 * 36, tail.length, 0xff787878);
        assertFalse(SonyThumbPadding.hasPadding(tail));
    }
}
