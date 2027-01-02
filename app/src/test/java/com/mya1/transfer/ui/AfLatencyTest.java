package com.mya1.transfer.ui;

import org.junit.Test;
import static org.junit.Assert.*;

public class AfLatencyTest {
    @Test public void horizonUsesFrameAgeOnceAndCapsStalls() {
        assertEquals(88_000_000L, AfLatency.horizon(20_000_000L,4_000_000L));
        assertEquals(100_000_000L, AfLatency.horizon(150_000_000L,8_000_000L));
        assertEquals(24_000_000L, AfLatency.horizon(12_000_000L,2_000_000L,true));
        assertEquals(40_000_000L, AfLatency.horizon(150_000_000L,8_000_000L,true));
    }

    @Test public void reportUsesPairedTimestampsAndResets() {
        AfLatency stats = new AfLatency();
        for (int i=0; i<60; i++) {
            long q = (i%2==0 ? 20 : 30)*1_000_000L;
            String report = stats.record(0,q,32_000_000L,36_000_000L);
            if (i<59) assertNull(report);
            else assertTrue(report.contains("36.0/36.0"));
        }
        assertNull(stats.record(0,1,2,3));
    }
}
