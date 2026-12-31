package com.mya1.transfer.ui;

import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.FutureTask;
import java.util.concurrent.TimeUnit;
import org.junit.Test;
import static org.junit.Assert.*;

public class LiveOrderTest {
    private final LiveOrder<Integer,List<Tracks.Mark>> order=new LiveOrder<>(0);
    private final Tracks tracker=new Tracks();

    private LiveOrder.Frame<Integer> next(int n) {
        assertTrue(order.offer(n,n*10_000_000L));
        return order.take();
    }

    private boolean finish(LiveOrder.Frame<Integer> f,float x) {
        var box=new Tracks.Box(5,.9f,x,.5f,.2f,.2f);
        return order.finish(f,()->tracker.update(List.of(box),f.receivedNs()/1_000_000L));
    }

    @Test public void slowFrameCannotChangeIdPositionOrTrail() throws Exception {
        var first=next(1);
        var delayed=next(2);
        var newer=next(3);
        assertTrue(finish(first,.40f));
        assertEquals(1,order.poll().get(0).id());
        CountDownLatch resume=new CountDownLatch(1);
        FutureTask<Boolean> old=new FutureTask<>(()->{
            resume.await(2,TimeUnit.SECONDS);
            return finish(delayed,.9f);
        });
        new Thread(old).start();
        assertTrue(finish(newer,.42f));
        resume.countDown();
        assertFalse(old.get(2,TimeUnit.SECONDS));
        assertEquals(.42f,order.poll().get(0).box().x(),.0001f);
        assertTrue(finish(next(4),.43f));
        var mark=order.poll().get(0);
        assertEquals(1,mark.id());
        assertEquals(3,mark.trail().size());
        assertEquals(1,order.late());
    }

    @Test public void newestCompletionReplacesUndrawnResultEvenIfEmpty() {
        var first=next(1);
        var delayed=next(2);
        var latest=next(3);
        assertTrue(finish(first,.5f));
        assertFalse(order.finish(latest,List::of)); // already has a render callback
        assertTrue(order.poll().isEmpty());
        assertFalse(order.finish(delayed,()->{throw new AssertionError("stale tracker update");}));
        assertFalse(finish(latest,.3f));
        assertNull(order.poll());
    }

    @Test public void blockedWorkersKeepOnlyNewestWaitingImage() {
        var inFlight=next(1);
        assertTrue(order.offer(2,20_000_000));
        assertTrue(order.offer(4,40_000_000));
        assertFalse(order.offer(3,30_000_000));
        assertTrue(finish(inFlight,.5f)); // incoming frames alone cannot starve display
        assertEquals(4,(int)order.take().image());
        assertFalse(order.pending());
        assertNull(order.take());
        assertEquals(1,order.replaced());
    }

    @Test public void stopAndRestartIsolatePendingRunningAndReadyFrames() {
        var old=next(1);
        var running=next(2);
        assertTrue(finish(old,.1f));
        assertTrue(order.offer(3,30_000_000));
        order.close();
        assertNull(order.poll());
        assertNull(order.take());
        assertFalse(order.offer(4,40_000_000));
        assertFalse(finish(running,.5f));
        var restarted=new LiveOrder<Integer,Integer>(50_000_000);
        assertFalse(restarted.offer(4,40_000_000));
        assertTrue(restarted.offer(6,60_000_000));
    }
}
