package com.mya1.transfer.ui;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import org.junit.Test;
import static org.junit.Assert.*;

public class LiveCommandsTest {
    private final LiveCommands queue = new LiveCommands();
    private final List<String> sent = new ArrayList<>();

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
}
