package com.mya1.transfer.ptp;

import org.junit.Test;
import static org.junit.Assert.assertEquals;

public final class FocusRateTest {
    @Test public void rollingSecondExcludesLeftEdgeAndResetsOnDisconnect() {
        FocusRate rate = new FocusRate();
        assertEquals(1, rate.acknowledge(123));
        assertEquals(2, rate.acknowledge(999_999_999));
        assertEquals(2, rate.acknowledge(1_000_000_123));
        assertEquals(1, rate.acknowledge(3_000_000_000L));
        rate.reset();
        assertEquals(1, rate.acknowledge(3_000_000_001L));
    }
}
