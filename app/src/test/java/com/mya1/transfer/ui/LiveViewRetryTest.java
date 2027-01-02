package com.mya1.transfer.ui;

import org.junit.Test;
import static org.junit.Assert.assertEquals;

public class LiveViewRetryTest {
    @Test public void persistentErrorsBackOffAndStatsDoNotResetDelay() {
        LiveViewRetry retry = new LiveViewRetry();
        for (int ms : new int[]{8,16,32,64,120,120}) {
            assertEquals(ms, retry.failure(0x1009, 0x200F));
        }
        assertEquals(6, retry.misses);
        assertEquals(360, retry.waitMs);
        retry.clearStats();
        assertEquals(120, retry.failure(0x1009, 0x200F));
        retry.success();
        assertEquals(8, retry.failure(0x1009, 0x200F));
    }

    @Test public void otherCommandsAndErrorsKeepConservativeDelay() {
        LiveViewRetry retry = new LiveViewRetry();
        assertEquals(120, retry.failure(0x923D, 0x200F));
        assertEquals(120, retry.failure(0x1009, 0x2019));
        assertEquals(120, retry.failure(new java.io.IOException()));
        assertEquals(30, retry.emptyFrame());
        assertEquals(3, retry.other);
        assertEquals(1, retry.empty);
        assertEquals(390, retry.waitMs);
    }
}
