package com.mya1.transfer.ui;

import com.mya1.transfer.ptp.LiveViewBuffer;
import org.junit.Test;
import com.mya1.transfer.ptp.SonyRemoteControl.JpegSlice;
import java.util.concurrent.FutureTask;
import java.util.concurrent.TimeUnit;
import static org.junit.Assert.*;

public class LiveFramesTest {
    private final LiveFrames frames = new LiveFrames();
    private void submit(int seq) {
        LiveViewBuffer owner=frames.acquire();
        frames.publish(new LiveFrames.Packet(owner,null,seq,seq));
    }
    @Test public void comparesOnlyJpegAndForcesRefreshAfter200ms() {
        byte[] a = {11,22,33,44,55}, b = {99,99,22,33,44};
        var first = new LiveFrames.Packet(null,new JpegSlice(a,1,3),0,0);
        var second = new LiveFrames.Packet(null,new JpegSlice(b,2,3),0,199_999_999);
        assertFalse(second.repeats(null));
        assertTrue(second.repeats(first));
        assertFalse(new LiveFrames.Packet(null,second.jpeg(),0,200_000_000).repeats(first));
        b[4]++;
        assertFalse(second.repeats(first));
    }

    @Test public void slowDecoderKeepsOwnershipAndGetsOnlyNewestNext() throws Exception {
        submit(1);
        var held=frames.take();
        for(int i=2;i<=1000;i++) submit(i);
        var newest=frames.take();
        assertNotSame(held.owner(),newest.owner());
        assertEquals(1000,newest.received());
        assertEquals(998,frames.replaced());
        frames.release(held.owner());
        frames.release(newest.owner());
    }
    @Test public void closeDiscardsPendingAndRejectsLateUsbCompletion() throws Exception {
        submit(1);
        frames.close();
        submit(2);
        assertNull(frames.take());
    }
    @Test public void stopWakesWaitingDecoder() throws Exception {
        var read=new FutureTask<>(frames::take);
        new Thread(read).start();
        frames.close();
        assertNull(read.get(1,TimeUnit.SECONDS));
    }
}
