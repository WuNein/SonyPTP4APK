package com.mya1.transfer.ui;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import org.junit.Test;
import static org.junit.Assert.*;

public class LiveCommandsTest {
    private final LiveCommands queue = new LiveCommands();
    private final List<String> sent = new ArrayList<>();

    @Test(timeout=2000) public void queuedSelectionSkipsRetryDelay() throws Exception {
        tap("a");
        queue.awaitCommand(10000);
        drain();
        assertEquals(Arrays.asList("a"), sent);
    }

    @Test(timeout=2000) public void selectionWakesWaitingReader() throws Exception {
        var entered = new java.util.concurrent.CountDownLatch(1);
        Thread producer = new Thread(() -> {
            try { entered.await(); } catch (InterruptedException e) { return; }
            tap("b");
        });
        producer.start();
        synchronized (queue) {
            entered.countDown();
            queue.awaitCommand(10000);
        }
        producer.join();
        drain();
        assertEquals(Arrays.asList("b"), sent);
    }

    private void tap(String point) {
        queue.focus(false,version -> sent.add(point));
    }

    private void drain() {
        int remaining = queue.size();
        while (remaining-- > 0) queue.poll().run();
    }

    @Test public void burstKeepsOnlyLastUnsentPoint() {
        for (int i=0;i<100;i++) tap("point"+i);
        assertEquals(1,queue.size());
        drain();
        assertEquals(Arrays.asList("point99"),sent);
        assertEquals(99,queue.merged());
    }

    @Test public void shutterAndSettingsPreservePriorPoint() {
        tap("a"); tap("b");
        queue.add(() -> sent.add("shutter"));
        tap("c");
        queue.add(() -> sent.add("setting"));
        tap("d"); tap("e");
        drain();
        assertEquals(Arrays.asList("b","shutter","c","setting","e"),sent);
    }

    @Test public void cancelSupersedesTapButPrecedesNextSelection() {
        tap("a");
        queue.focus(true,version -> {
            sent.add("cancel");
            assertFalse(queue.current(version));
        });
        tap("b");
        drain();
        assertEquals(Arrays.asList("cancel","b"),sent);
    }

    @Test public void lateAckAndNewTapsDuringPress() {
        queue.focus(false,version -> {
            tap("b"); tap("c");
            assertFalse(queue.current(version));
        });
        drain();
        assertTrue(sent.isEmpty());
        assertEquals(1,queue.size());
        drain();
        assertEquals(Arrays.asList("c"),sent);
        assertNull(queue.poll());
    }

    @Test public void previousFrameCannotReleaseCurrentWindow() throws Exception {
        long now = System.nanoTime();
        queue.signalAiDone(now - 1);
        queue.awaitAfWindow(now, 10);
        assertTrue(System.nanoTime() - now >= 10_000_000L);
    }

    @Test(timeout=2000) public void afWindowWakesImmediatelyOnFocusCommand() throws Exception {
        long seq = System.nanoTime();
        var entered = new java.util.concurrent.CountDownLatch(1);
        Thread worker = new Thread(() -> {
            try { entered.await(); } catch (InterruptedException e) { return; }
            tap("af");
        });
        worker.start();
        boolean hasCmd;
        synchronized (queue) {
            entered.countDown();
            hasCmd = queue.awaitAfWindow(seq, 5000);
        }
        worker.join();
        assertTrue(hasCmd);
        drain();
        assertEquals(Arrays.asList("af"), sent);
    }

    @Test(timeout=2000) public void afWindowWakesImmediatelyWhenAiNeedsNoAf() throws Exception {
        long seq = System.nanoTime();
        var entered = new java.util.concurrent.CountDownLatch(1);
        Thread worker = new Thread(() -> {
            try { entered.await(); } catch (InterruptedException e) { return; }
            queue.signalAiDone(seq);
        });
        worker.start();
        boolean hasCmd;
        synchronized (queue) {
            entered.countDown();
            hasCmd = queue.awaitAfWindow(seq, 5000);
        }
        worker.join();
        assertFalse(hasCmd);
    }
}
