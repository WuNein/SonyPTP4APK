package com.mya1.transfer.ui;
import org.junit.Test;
import static org.junit.Assert.*;

public class TurboFollowTest {
    @Test public void keepAliveNeverRewindsOrRebasesVelocity() {
        TurboFollow t = new TurboFollow();
        t.observe(1,10_000_000L,.3f,.5f);
        t.observe(1,30_000_000L,.32f,.5f);
        assertEquals(.55f,t.vx(),.001f);
        float hold=t.holdX(20_000_000L);
        assertTrue(hold>.32f);
        assertEquals(hold,t.holdX(90_000_000L),0f);
        t.observe(1,60_000_000L,.35f,.5f);
        assertEquals(.7975f,t.vx(),.001f);
        t.observe(1,80_000_000L,.34f,.5f);
        assertEquals(0f,t.vx(),0f);
        t.observe(1,100_000_000L,.34f,.5f);
        assertEquals(.34f,t.holdX(30_000_000L),0f);
        t.observe(2,120_000_000L,.8f,.2f);
        assertEquals(0f,t.vx(),0f);
        assertEquals(0f,t.vy(),0f);
    }

    @Test public void fastInferenceCanCatchRequestButSlowFramesBackOff() {
        TurboFollow t = new TurboFollow();
        assertEquals(0,t.windowMs(100_000_000L));
        for(int i=0;i<4;i++) t.record(0,6_000_000L,12_000_000L,24_000_000L);
        assertEquals(8,t.windowMs(112_000_000L));
        t.windowMs(130_000_000L);
        t.windowMs(148_000_000L);
        assertEquals(0,t.windowMs(166_000_000L));
        assertEquals(0,t.windowMs(178_000_000L));
        assertEquals(8,t.windowMs(680_000_000L));
        t.record(0,18_000_000L,20_000_000L,30_000_000L);
        assertEquals(0,t.windowMs(692_000_000L));
    }

    @Test public void statsSeparateSubmissionAndReply() {
        TurboFollow t = new TurboFollow();
        String report=null;
        for(int i=0;i<60;i++) report=t.record(0,6_000_000L,11_000_000L,24_000_000L);
        assertTrue(report.contains("11.0/11.0"));
        assertTrue(report.contains("13.0/13.0"));
    }
}
