package com.mya1.transfer.ui;

import org.junit.Test;
import java.util.ArrayList;
import java.util.List;
import static org.junit.Assert.*;

public class FollowPointTest {
    private static final long MS = 1_000_000L;
    private final FollowPoint target = new FollowPoint();

    private Tracks.Mark mark(int id, int label, float score, float x, float y, float w, float h) {
        return new Tracks.Mark(id, new Tracks.Box(label, score, x, y, w, h), List.of());
    }

    private Tracks.Mark mark(int id, float x, float width) {
        return mark(id, 0, .85f, x, .5f, width, .12f);
    }

    @Test public void smallestContainingBoxAndDeliberateUnlock() {
        var boxes = List.of(mark(1, .5f, .3f), mark(2, .5f, .12f));
        assertNull(target.select(boxes, .1f, .1f, 0));
        assertNotNull(target.select(boxes, .5f, .5f, 0));
        assertEquals(2, target.id());
        assertEquals(FollowPoint.State.LOCKED, target.state());
        assertTrue(target.holdAf());
        target.clear();
        assertEquals(FollowPoint.State.IDLE, target.state());
        assertFalse(target.holdAf());
        assertNull(target.update(boxes, 100 * MS));
    }

    @Test public void rateLimitAndDeadbandWhileLocked() {
        target.select(List.of(mark(1, .5f, .2f)), .5f, .5f, 0);
        assertNull(target.update(List.of(mark(1, .54f, .2f)), 10 * MS));
        target.select(List.of(mark(1, .5f, .2f)), .5f, .5f, 0);
        assertNull(target.update(List.of(mark(1, .501f, .2f)), 25 * MS));
        assertNotNull(target.update(List.of(mark(1, .55f, .2f)), 40 * MS));
        assertEquals(FollowPoint.State.LOCKED, target.state());
        assertTrue(target.holdAf());
    }

    @Test public void briefFlickerUnderGraceKeepsAfHeld() {
        target.select(List.of(mark(1, .5f, .2f)), .5f, .5f, 0);
        assertNull(target.update(List.of(), 150 * MS));
        assertEquals(FollowPoint.State.LOCKED, target.state());
        assertTrue(target.holdAf());
        var emitted = target.update(List.of(mark(1, .53f, .2f)), 220 * MS);
        assertNotNull(emitted);
        assertEquals(1, target.id());
        assertTrue(target.holdAf());
    }

    @Test public void seamlessHandoffDuringGraceWhenNearbyIdFlips() {
        target.select(List.of(mark(1, .50f, .14f)), .50f, .5f, 0);
        // Fast pan flips ID 1 -> 9 at dist=0.12 within 120ms: seamlessly follows without dropping S1!
        var re = target.update(List.of(mark(9, .62f, .14f)), 120 * MS);
        assertNotNull(re);
        assertEquals(FollowPoint.State.LOCKED, target.state());
        assertEquals(9, target.id());
        assertTrue(target.holdAf());
    }

    @Test public void missingOverGraceReleasesAfThenReacquiresSameId() {
        target.select(List.of(mark(1, .5f, .2f)), .5f, .5f, 0);
        assertNull(target.update(List.of(), 300 * MS));
        assertEquals(FollowPoint.State.SEARCHING, target.state());
        assertFalse(target.holdAf());
        assertEquals(0, target.id());

        var re = target.update(List.of(mark(1, .502f, .2f)), 600 * MS);
        assertNotNull(re);
        assertEquals(FollowPoint.State.LOCKED, target.state());
        assertTrue(target.holdAf());
        assertTrue(target.justReacquired());
        assertEquals(1, target.id());
    }

    @Test public void picksClosestSameClassWhenMultiplePresent() {
        target.select(List.of(mark(1, .45f, .14f)), .45f, .5f, 0);
        assertNull(target.update(List.of(), 300 * MS));
        assertEquals(FollowPoint.State.SEARCHING, target.state());

        // #2 is closer (x=0.58) than #3 (x=0.90) -> immediately picks #2
        var re = target.update(List.of(mark(2, .58f, .14f), mark(3, .90f, .14f)), 400 * MS);
        assertNotNull(re);
        assertEquals(FollowPoint.State.LOCKED, target.state());
        assertEquals(2, target.id());
        assertTrue(target.justReacquired());
    }

    @Test public void fullFrameFallbackChasesFarSameClassAfterTwoFrames() {
        target.select(List.of(mark(1, .15f, .14f)), .15f, .5f, 0);
        assertNull(target.update(List.of(), 300 * MS));
        assertEquals(FollowPoint.State.SEARCHING, target.state());

        // Same-class object appears on far opposite side (dist=0.70):
        // Frame 1 confirms candidate, Frame 2 chases and locks onto it!
        assertNull(target.update(List.of(mark(8, .85f, .14f)), 700 * MS));
        assertEquals(FollowPoint.State.SEARCHING, target.state());

        var re = target.update(List.of(mark(8, .85f, .14f)), 740 * MS);
        assertNotNull(re);
        assertEquals(FollowPoint.State.LOCKED, target.state());
        assertEquals(8, target.id());
        assertTrue(target.holdAf());
        assertTrue(target.justReacquired());
    }

    @Test public void neverLocksOntoWrongClass() {
        target.select(List.of(mark(1, 0, .9f, .50f, .5f, .14f, .14f)), .50f, .5f, 0);
        assertNull(target.update(List.of(), 300 * MS));

        assertNull(target.update(List.of(mark(5, 2, .9f, .50f, .5f, .14f, .14f)), 400 * MS));
        assertNull(target.update(List.of(mark(5, 2, .9f, .50f, .5f, .14f, .14f)), 450 * MS));
        assertEquals(FollowPoint.State.SEARCHING, target.state());
        assertFalse(target.holdAf());
    }

    @Test public void speedPresetsControlCadenceAndSlewRate() {
        // SMOOTH: 160ms interval and max 0.06 step per emission (cinematic glide)
        target.setSpeed(FollowPoint.Speed.SMOOTH);
        target.select(List.of(mark(1, .20f, .14f)), .20f, .5f, 0);
        assertNull(target.update(List.of(mark(1, .60f, .14f)), 80 * MS));
        var smoothEmit = target.update(List.of(mark(1, .60f, .14f)), 170 * MS);
        assertNotNull(smoothEmit);
        assertTrue("SMOOTH should slew-limit step to <= 0.06, got " + (smoothEmit.x() - .20f),
                smoothEmit.x() - .20f <= 0.061f);

        // SPORT: 0ms interval (every frame) and immediate SportAim snap (no slew cap)
        target.setSpeed(FollowPoint.Speed.SPORT);
        target.select(List.of(mark(2, .20f, .14f)), .20f, .5f, 0);
        var sportEmit = target.update(List.of(mark(2, .60f, .14f)), 12 * MS);
        assertNotNull(sportEmit);
        assertTrue("SPORT should respond rapidly without heavy slew lag, got x=" + sportEmit.x(),
                sportEmit.x() > 0.55f);
    }

    private static float[] solidDesc(int top, int mid, int bot) {
        int[] px = new int[60 * 60];
        for (int y = 0; y < 60; y++) {
            int c = y < 20 ? top : (y < 40 ? mid : bot);
            for (int x = 0; x < 60; x++) px[y * 60 + x] = c;
        }
        return AppearanceDescriptor.extractFromArgb(px, 60, 60,
                new Tracks.Box(0, 0.9f, 0.5f, 0.5f, 0.9f, 0.9f));
    }

    @Test public void appearanceReIdPrefersOriginalSubjectOverCloserDistractor() {
        float[] redCar = solidDesc(0xFFE53935, 0xFFD32F2F, 0xFF222222);
        float[] blueCar = solidDesc(0xFF1E88E5, 0xFF1565C0, 0xFF222222);

        // Lock onto red car #1 at x=0.45
        target.select(List.of(mark(1, 2, .9f, .45f, .5f, .14f, .12f)),
                java.util.Map.of(1, redCar), .45f, .5f, 0);
        assertTrue(target.hasAppearance());

        // Occluded >250ms -> SEARCHING
        assertNull(target.update(List.of(), java.util.Map.of(), 300 * MS));
        assertEquals(FollowPoint.State.SEARCHING, target.state());

        // Two cars appear: blue distractor #2 VERY close (x=0.48), original red car #3 further (x=0.72)
        // Appearance Re-ID should snap straight back to red car #3 in 1 frame!
        var re = target.update(
                List.of(mark(2, 2, .9f, .48f, .5f, .14f, .12f),
                        mark(3, 2, .9f, .72f, .5f, .14f, .12f)),
                java.util.Map.of(2, blueCar, 3, redCar),
                400 * MS);
        assertNotNull(re);
        assertEquals(FollowPoint.State.LOCKED, target.state());
        assertEquals(3, target.id());
        assertTrue("Expected high appearance match > 0.85, got " + target.lastReacquireSimilarity(),
                target.lastReacquireSimilarity() > 0.85f);
    }

    @Test public void graceHandoffRejectsVisuallyDissimilarBystander() {
        float[] redSubject = solidDesc(0xFFE53935, 0xFFD32F2F, 0xFF222222);
        float[] greenBystander = solidDesc(0xFF43A047, 0xFF2E7D32, 0xFF222222);

        target.select(List.of(mark(1, .50f, .14f)), java.util.Map.of(1, redSubject), .50f, .5f, 0);
        // Within 120ms grace, #1 disappears behind a green bystander #9 right at x=0.52.
        // Should NOT seamlessly hand off S1 to the wrong-color bystander!
        assertNull(target.update(List.of(mark(9, .52f, .14f)), java.util.Map.of(9, greenBystander), 120 * MS));
        assertEquals(1, target.id());
    }

    @Test public void appearanceTemplateFrozenDuringOverlapPreventsPoisoning() {
        float[] redSubject = solidDesc(0xFFE53935, 0xFFD32F2F, 0xFF222222);
        float[] blueOccluder = solidDesc(0xFF1E88E5, 0xFF1565C0, 0xFF222222);

        target.select(List.of(mark(1, .50f, .16f)), java.util.Map.of(1, redSubject), .50f, .5f, 0);
        // Repeated overlapping frames where occluder #2 overlaps #1 and #1's crop looks blue:
        for (int i = 1; i <= 10; i++) {
            target.update(
                    List.of(mark(1, .50f, .16f), mark(2, .54f, .16f)),
                    java.util.Map.of(1, blueOccluder, 2, blueOccluder),
                    i * 40 * MS);
        }
        // Now lose both, then red #5 and blue #6 separate -> must still prefer red #5!
        assertNull(target.update(List.of(), java.util.Map.of(), 750 * MS));
        var re = target.update(
                List.of(mark(5, .65f, .16f), mark(6, .52f, .16f)),
                java.util.Map.of(5, redSubject, 6, blueOccluder),
                820 * MS);
        assertNotNull(re);
        assertEquals(5, target.id());
    }

    @Test public void releaseOnlyUnclaimedImagesOnce() {
        var dropped = new ArrayList<Integer>();
        LiveOrder<Integer, Integer> q = new LiveOrder<>(0, dropped::add);
        q.offer(1, 1);
        q.offer(2, 2);
        assertEquals(Integer.valueOf(2), q.take().image());
        q.offer(3, 3);
        q.close();
        q.close();
        assertFalse(q.offer(4, 4));
        assertEquals(List.of(1, 3), dropped);
    }
}
