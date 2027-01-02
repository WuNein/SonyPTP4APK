package com.mya1.transfer.ui;

import java.util.ArrayList;
import java.util.List;
import org.junit.Test;
import static org.junit.Assert.*;

public class TrackingAfTest {
    @Test public void stationaryOrMovingTargetKeepsOnePress() throws Exception {
        List<Boolean> actions=new ArrayList<>();
        TrackingAf af=new TrackingAf(actions::add);
        af.sync(0);
        for (int i=0;i<300;i++) af.sync(8);
        assertEquals(List.of(true),actions);
        af.sync(9);
        af.sync(0);
        af.sync(0);
        assertEquals(List.of(true,false,true,false),actions);
    }

    @Test public void missingPressAckAttemptsRelease() {
        List<Boolean> actions=new ArrayList<>();
        TrackingAf af=new TrackingAf(pressed -> {
            actions.add(pressed);
            if (pressed) throw new Exception("timeout");
        });
        try { af.sync(1); fail(); } catch (Exception expected) { }
        assertEquals(List.of(true,false),actions);
        assertFalse(af.held());
    }

    @Test public void failedReleaseRetainsOwnershipForRetry() throws Exception {
        List<Boolean> actions=new ArrayList<>();
        TrackingAf af=new TrackingAf(pressed -> {
            actions.add(pressed);
            if (actions.size()==2) throw new Exception("busy");
        });
        af.sync(1);
        try { af.sync(0); fail(); } catch (Exception expected) { }
        assertTrue(af.held());
        af.sync(0);
        assertEquals(List.of(true,false,false),actions);
    }
}
