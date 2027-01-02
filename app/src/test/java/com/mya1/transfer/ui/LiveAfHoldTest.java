package com.mya1.transfer.ui;

import org.junit.Test;
import static org.junit.Assert.*;

public class LiveAfHoldTest {
    private int time, reads;

    @Test public void keepsPreviewAndPreservesBothDurations() throws Exception {
        for (int duration : new int[]{220,380}) {
            reads = time = 0;
            LiveAfHold.run(duration, () -> time*1000000L, timeout -> {
                assertTrue(timeout<=100 && timeout<=duration-time && timeout>40);
                time += 9;
                return ++reads%2==0 ? 16 : 0;
            }, delay -> time+=delay);
            assertEquals(duration,time);
            assertTrue(reads>=10);
        }
    }

    @Test public void longBackoffCannotExtendHold() throws Exception {
        LiveAfHold.run(220, () -> time*1000000L, timeout -> {
            time+=15;
            return 120;
        }, delay -> time+=delay);
        assertEquals(220,time);
    }

    @Test(expected=InterruptedException.class)
    public void interruptionPropagatesToRelease() throws Exception {
        LiveAfHold.run(380, () -> 0L, timeout -> { throw new InterruptedException(); },
                delay -> fail());
    }
}
