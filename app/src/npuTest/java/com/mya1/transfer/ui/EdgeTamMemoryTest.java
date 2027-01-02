package com.mya1.transfer.ui;

import org.junit.Test;
import java.nio.FloatBuffer;
import static org.junit.Assert.*;

public class EdgeTamMemoryTest {
    private static final long MS = 1_000_000L;

    @Test public void earlyPointCannotModifyConfirmedMotionOrSurviveAnOldFrame() {
        EdgeTamMemory memory = new EdgeTamMemory();
        memory.initConditioning(fill(EdgeTamMemory.SLOT_FLOATS,1),fill(256,11),
                .5f,.5f,.1f,.1f,1200,0);
        memory.setSpeed(FollowPoint.Speed.SPORT);
        SportAim result = new SportAim();
        assertTrue(memory.previewSpot(.52f,.5f,20*MS,16*MS,result));
        assertFalse(memory.previewSpot(.52f,.5f,60*MS,16*MS,result));
        assertEquals(.5f,memory.filteredX(),0f);
        assertEquals(0,memory.ramUpdates());
        memory.setSpeed(FollowPoint.Speed.FAST);
        assertFalse(memory.previewSpot(.52f,.5f,20*MS,16*MS,result));
        memory.clear();
        assertFalse(memory.previewSpot(.52f,.5f,20*MS,16*MS,result));
    }

    @Test public void compactAttentionPacksAnchorNewestDrmAndNewestRam() {
        EdgeTamMemory m = new EdgeTamMemory();
        m.initConditioning(fill(EdgeTamMemory.SLOT_FLOATS,1),fill(256,11),
                .5f,.5f,.1f,.1f,1200,0);
        FloatBuffer mem=FloatBuffer.allocate(3*EdgeTamMemory.SLOT_FLOATS);
        FloatBuffer ptr=FloatBuffer.allocate(3*256);
        FloatBuffer valid=FloatBuffer.allocate(3), ptrValid=FloatBuffer.allocate(3);
        m.packIntoBuffers(mem,ptr,valid,ptrValid);
        assertArrayEquals(new float[]{1,0,0},valid.array(),0);
        for (int i=2;i<=4;i++) m.commitMemory(EdgeTamMemory.StoreAction.RAM_AND_DRM,
                fill(EdgeTamMemory.SLOT_FLOATS,i),fill(256,10+i));
        m.commitMemory(EdgeTamMemory.StoreAction.RAM_ONLY,fill(EdgeTamMemory.SLOT_FLOATS,5),fill(256,15));
        m.packIntoBuffers(mem,ptr,valid,ptrValid);
        assertArrayEquals(new float[]{1,1,1},valid.array(),0);
        assertArrayEquals(valid.array(),ptrValid.array(),0);
        int i=0;
        for (int expected:new int[]{1,4,5}) {
            assertEquals(expected,mem.get(i*EdgeTamMemory.SLOT_FLOATS),0);
            assertEquals(expected+10,ptr.get(i*256),0);
            i++;
        }
    }

    private static float[] fill(int len, float v) {
        float[] a = new float[len];
        java.util.Arrays.fill(a, v);
        return a;
    }

    @Test
    public void conditioningAnchorNeverEvictedAndRamShiftsToSlot6() {
        EdgeTamMemory mem = new EdgeTamMemory();
        mem.initConditioning(fill(EdgeTamMemory.SLOT_FLOATS, 1f), fill(EdgeTamMemory.PTR_DIM, 1f),
                0.5f, 0.5f, 0.16f, 0.16f, 1200, 0L);

        assertTrue(mem.isSlotValid(0));
        assertFalse(mem.isSlotValid(EdgeTamMemory.NUM_SLOTS - 1));

        // 10 clean tracking frames (RAM_STRIDE=3 -> frames 1, 4, 7, 10 commit to RAM)
        for (int i = 1; i <= 10; i++) {
            var d = mem.evaluate(4.0f, 0.90f, 1220, 0.5f + i * 0.005f, 0.5f, 0.16f, 0.16f, i * 33 * MS);
            assertTrue(d.visible());
            if (d.storeAction() != EdgeTamMemory.StoreAction.NONE) {
                mem.commitMemory(d.storeAction(), fill(EdgeTamMemory.SLOT_FLOATS, 10f + i),
                        fill(EdgeTamMemory.PTR_DIM, 10f + i));
            }
        }

        int newestSlot = EdgeTamMemory.NUM_SLOTS - 1;
        assertTrue(mem.isSlotValid(0));
        assertTrue(mem.isSlotValid(EdgeTamMemory.RAM_START));
        assertTrue(mem.isSlotValid(newestSlot));
        assertEquals(4, mem.ramUpdates());

        FloatBuffer memBuf = FloatBuffer.allocate(EdgeTamMemory.NUM_SLOTS * EdgeTamMemory.SLOT_FLOATS);
        FloatBuffer ptrBuf = FloatBuffer.allocate(EdgeTamMemory.NUM_SLOTS * EdgeTamMemory.PTR_DIM);
        FloatBuffer slotMask = FloatBuffer.allocate(EdgeTamMemory.NUM_SLOTS);
        FloatBuffer ptrMask = FloatBuffer.allocate(EdgeTamMemory.NUM_SLOTS);
        mem.packIntoBuffers(memBuf, ptrBuf, slotMask, ptrMask);

        // Slot 0 must still be conditioning frame (value 1.0), newest slot latest (20.0)
        assertEquals(1f, memBuf.get(0), 1e-5f);
        assertEquals(20f, memBuf.get(newestSlot * EdgeTamMemory.SLOT_FLOATS), 1e-5f);
        assertEquals(1f, slotMask.get(0), 1e-5f);
        assertEquals(1f, slotMask.get(newestSlot), 1e-5f);
    }

    @Test
    public void samuraiRejectsOccludedAndLowConfidenceFramesWithoutPoisoningMemory() {
        EdgeTamMemory mem = new EdgeTamMemory();
        mem.initConditioning(fill(EdgeTamMemory.SLOT_FLOATS, 1f), fill(EdgeTamMemory.PTR_DIM, 1f),
                0.5f, 0.5f, 0.15f, 0.15f, 1000, 0L);

        // Occluded frame (negative obj_logit) under grace (<250ms): LOCKED, no memory commit!
        var d1 = mem.evaluate(-2.5f, 0.10f, 0, 0.5f, 0.5f, 0f, 0f, 120 * MS);
        assertFalse(d1.visible());
        assertEquals(FollowPoint.State.LOCKED, d1.state());
        assertEquals(EdgeTamMemory.StoreAction.NONE, d1.storeAction());

        // Occluded >250ms -> enters SEARCHING (releases S1!)
        var d2 = mem.evaluate(-3.0f, 0.05f, 0, 0.5f, 0.5f, 0f, 0f, 300 * MS);
        assertEquals(FollowPoint.State.SEARCHING, d2.state());
        assertEquals(EdgeTamMemory.StoreAction.NONE, d2.storeAction());

        // Weak ambiguous jump far across screen while locked is also blocked by SAMURAI motion gate
        mem.initConditioning(fill(EdgeTamMemory.SLOT_FLOATS, 1f), fill(EdgeTamMemory.PTR_DIM, 1f),
                0.2f, 0.5f, 0.12f, 0.12f, 1000, 0L);
        var dJump = mem.evaluate(1.2f, 0.35f, 900, 0.85f, 0.5f, 0.12f, 0.12f, 40 * MS);
        assertFalse("Weak distant jump should be rejected by SAMURAI motion gate", dJump.visible());
        assertEquals(EdgeTamMemory.StoreAction.NONE, dJump.storeAction());
    }

    @Test
    public void damPopulatesDistractorSlotsOnAmbiguityAndReacquiresCleanly() {
        EdgeTamMemory mem = new EdgeTamMemory();
        mem.initConditioning(fill(EdgeTamMemory.SLOT_FLOATS, 1f), fill(EdgeTamMemory.PTR_DIM, 1f),
                0.5f, 0.5f, 0.16f, 0.16f, 1200, 0L);

        // Advance 8 frames to clear DRM cooldown, then inject distractor stress:
        for (int i = 1; i <= 7; i++) {
            var d = mem.evaluate(4.0f, 0.92f, 1200, 0.5f + i * 0.002f, 0.5f, 0.16f, 0.16f, i * 33 * MS);
            mem.commitMemory(d.storeAction(), fill(EdgeTamMemory.SLOT_FLOATS, 2f), fill(EdgeTamMemory.PTR_DIM, 2f));
        }
        // Distractor stress: high obj_logit (+2.5) but moderate IoU (0.73 < 0.82)
        // -> DAM4SAM should write BOTH RAM and DRM!
        var dStress = mem.evaluate(2.5f, 0.73f, 1180, 0.52f, 0.5f, 0.16f, 0.16f, 8 * 33 * MS);
        assertEquals(EdgeTamMemory.StoreAction.RAM_AND_DRM, dStress.storeAction());
        mem.commitMemory(dStress.storeAction(), fill(EdgeTamMemory.SLOT_FLOATS, 7f),
                fill(EdgeTamMemory.PTR_DIM, 7f));
        assertTrue(mem.isSlotValid(1)); // DRM slot 1 populated!
        assertEquals(1, mem.drmUpdates());

        // Lose target >250ms, then reappear cleanly -> justReacquired=true and immediate AF snap!
        assertEquals(FollowPoint.State.SEARCHING,
                mem.evaluate(-4.0f, 0.0f, 0, 0.5f, 0.5f, 0f, 0f, 600 * MS).state());
        var dBack = mem.evaluate(4.5f, 0.92f, 1250, 0.68f, 0.52f, 0.16f, 0.16f, 700 * MS);
        assertEquals(FollowPoint.State.LOCKED, dBack.state());
        assertTrue(dBack.justReacquired());
        assertTrue(dBack.emitAf());
        assertEquals(0.68f, dBack.afX(), 1e-4f);
    }

    @Test
    public void areaNormalizedGatesKeepSmallObjectsLockedOn768x512() {
        EdgeTamMemory mem = new EdgeTamMemory();
        mem.setMaskArea(192 * 128);
        mem.initConditioning(fill(EdgeTamMemory.SLOT_FLOATS, 1f), fill(EdgeTamMemory.PTR_DIM, 1f),
                0.5f, 0.5f, 0.06f, 0.06f, 20, 0L);

        // 14 foreground pixels on 192x128 (~0.06% of frame) should stay LOCKED and commit RAM!
        var d1 = mem.evaluate(3.5f, 0.78f, 14, 0.51f, 0.50f, 0.06f, 0.06f, 33 * MS);
        assertTrue(d1.visible());
        assertEquals(FollowPoint.State.LOCKED, d1.state());
        assertEquals(EdgeTamMemory.StoreAction.RAM_ONLY, d1.storeAction());

        // 8 foreground pixels should remain visible even though below memory-commit threshold (12)
        var d2 = mem.evaluate(3.2f, 0.72f, 8, 0.52f, 0.50f, 0.05f, 0.05f, 66 * MS);
        assertTrue(d2.visible());
        assertEquals(FollowPoint.State.LOCKED, d2.state());
    }
}
