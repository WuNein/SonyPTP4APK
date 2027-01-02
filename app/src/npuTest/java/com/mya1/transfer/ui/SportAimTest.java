package com.mya1.transfer.ui;

import static org.junit.Assert.*;
import org.junit.Test;

public class SportAimTest {
    @Test public void fastMotionBrakesAndReversesOnFirstMeasurement() {
        SportAim aim=new SportAim();
        aim.reset(.4f,.5f,0);
        aim.update(.42f,.5f,33_000_000L,.1f,.1f);
        aim.update(.44f,.5f,66_000_000L,.1f,.1f);
        assertEquals(.479f,aim.x,.002f);
        aim.update(.42f,.5f,99_000_000L,.1f,.1f);
        assertEquals(.42f,aim.x,0f);
        aim.update(.40f,.5f,132_000_000L,.1f,.1f);
        assertTrue(aim.x<.40f);
        aim.update(.40f,.5f,165_000_000L,.1f,.1f);
        assertEquals(.4f,aim.x,0f);
    }

    @Test public void jitterAndMissingFramesCannotCauseLargeExtrapolation() {
        SportAim aim=new SportAim();
        aim.reset(.5f,.5f,0);
        for (int i=1;i<15;i++) {
            float x=.5f+(i%2)*.001f;
            aim.update(x,.5f,33_000_000L*i,.2f,.1f);
            assertEquals(x,aim.x,0);
        }
        aim.update(.8f,.5f,700_000_000L,.2f,.1f);
        assertEquals(.8f,aim.x,0);
    }
}
