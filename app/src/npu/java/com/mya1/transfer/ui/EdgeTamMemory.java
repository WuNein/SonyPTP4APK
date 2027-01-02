package com.mya1.transfer.ui;

import java.nio.FloatBuffer;
import java.util.Arrays;

/**
 * Five stored slots: initial conditioning (0), two distractor memories (1, 2)
 * and two recent memories (3, 4). The compact graph receives the initial
 * conditioning and only the newest entry from each memory bank.
 */
final class EdgeTamMemory {
    static final int NUM_SLOTS = 5;
    static final int TOKENS_PER_SLOT = 512;
    static final int MEM_DIM = 64;
    static final int SLOT_FLOATS = TOKENS_PER_SLOT * MEM_DIM; // 32,768 floats
    static final int PTR_DIM = 256;

    static final int DRM_START = 1;
    static final int DRM_COUNT = 2; // slots 1, 2
    static final int RAM_START = 3;
    static final int RAM_COUNT = 2; // slots 3, 4 (slot 4 = newest)

    static final long LOSS_GRACE_NS = FollowPoint.LOSS_GRACE_NS; // 250 ms
    static final float SCORE_CEILING = 1.0f; // True [0, 1] IoU score from properly calibrated decoder

    enum StoreAction { NONE, RAM_ONLY, RAM_AND_DRM }

    record Decision(
            FollowPoint.State state,
            boolean visible,
            boolean justReacquired,
            boolean emitAf,
            float afX,
            float afY,
            float filteredX,
            float filteredY,
            StoreAction storeAction,
            float normIou
    ) {}

    private final float[][] memSlots = new float[NUM_SLOTS][SLOT_FLOATS];
    private final float[][] ptrSlots = new float[NUM_SLOTS][PTR_DIM];
    private final boolean[] slotValid = new boolean[NUM_SLOTS];
    private final boolean[] ptrValid = new boolean[NUM_SLOTS];

    private final KalmanPoint kalman = new KalmanPoint();
    private FollowPoint.Speed speed = FollowPoint.Speed.FAST;
    private FollowPoint.State state = FollowPoint.State.IDLE;

    private static final int RAM_STRIDE = 3; // Encode RAM every ~100ms (SAM2 stride, saves ~70% mem_enc work)
    private static final long RAM_MIN_GAP_NS = 90_000_000L; // Keep ~10 Hz RAM updates even at 60-120 fps Turbo
    private static final int DRM_MIN_GAP = 8; // Avoid overwriting DRM slots on consecutive frames
    private static final long DRM_MIN_GAP_NS = 240_000_000L;

    private long lastSeenNs;
    private long lastRamCommitNs;
    private long lastDrmCommitNs;
    private long lastEvalNs;
    private final SportAim sportAim = new SportAim();
    private long lastSentNs;
    private float sentX, sentY;
    private float trackW = 0.15f, trackH = 0.15f;
    private float baselineArea;
    private int maskArea = 256 * 256;
    private int drmCursor;
    private int framesSinceRam;
    private int framesSinceDrm;
    private int ramUpdates;
    private int drmUpdates;
    private int rejectedFrames;

    void setMaskArea(int pixels) { if (pixels >= 256) maskArea = pixels; }
    private int minVisiblePixels() { return Math.max(4, maskArea / 4096); }
    private int minMemPixels() { return Math.max(8, maskArea / 2048); }

    FollowPoint.Speed speed() { return speed; }
    void setSpeed(FollowPoint.Speed s) { if (s != null) speed = s; }
    FollowPoint.State state() { return state; }
    boolean active() { return state != FollowPoint.State.IDLE; }
    boolean previewSpot(float x, float y, long timeNs, long horizonNs, SportAim out) {
        if (speed != FollowPoint.Speed.SPORT || state != FollowPoint.State.LOCKED ||
                timeNs <= lastSeenNs || timeNs - lastSeenNs > 50_000_000L) return false;
        sportAim.project(x,y,timeNs,trackW,trackH,horizonNs,out);
        return Math.hypot(out.x-sentX,out.y-sentY) >= .003;
    }

    void rememberSpot(SportAim point, long timeNs) {
        sentX = point.x;
        sentY = point.y;
        lastSentNs = timeNs;
    }
    int ramUpdates() { return ramUpdates; }
    int drmUpdates() { return drmUpdates; }
    int rejectedFrames() { return rejectedFrames; }
    boolean isSlotValid(int idx) { return idx >= 0 && idx < NUM_SLOTS && slotValid[idx]; }
    float filteredX() { return kalman.isInitialized() ? kalman.x() : sentX; }
    float filteredY() { return kalman.isInitialized() ? kalman.y() : sentY; }

    void clear() {
        state = FollowPoint.State.IDLE;
        Arrays.fill(slotValid, false);
        Arrays.fill(ptrValid, false);
        kalman.clear();
        lastSeenNs = 0;
        lastRamCommitNs = 0;
        lastDrmCommitNs = 0;
        lastEvalNs = 0;
        lastSentNs = 0;
        baselineArea = 0f;
        drmCursor = 0;
        framesSinceRam = 0;
        framesSinceDrm = 0;
        ramUpdates = 0;
        drmUpdates = 0;
        rejectedFrames = 0;
    }

    /** Initializes tracking from the user's click segmentation result (stored permanently in Slot 0). */
    void initConditioning(float[] memFeat, float[] objPtr,
                          float aimX, float aimY, float boxW, float boxH,
                          int fgPixels, long timeNs) {
        clear();
        System.arraycopy(memFeat, 0, memSlots[0], 0, SLOT_FLOATS);
        System.arraycopy(objPtr, 0, ptrSlots[0], 0, PTR_DIM);
        slotValid[0] = true;
        ptrValid[0] = true;

        state = FollowPoint.State.LOCKED;
        lastSeenNs = lastSentNs = lastRamCommitNs = lastDrmCommitNs = lastEvalNs = timeNs;
        kalman.reset(aimX, aimY);
        sportAim.reset(aimX,aimY,timeNs);
        sentX = aimX;
        sentY = aimY;
        trackW = Math.max(0.04f, boxW);
        trackH = Math.max(0.04f, boxH);
        baselineArea = Math.max(minMemPixels(), fgPixels);
    }

    /**
     * Evaluates a tracking frame with SAMURAI motion-consistency gating and DAM4SAM distractor
     * heuristics, deciding AF point emission and whether/where to store memory.
     */
    Decision evaluate(float objLogit, float rawScore, int fgPixels,
                      float aimX, float aimY, float boxW, float boxH, long timeNs) {
        return evaluate(objLogit,rawScore,fgPixels,aimX,aimY,boxW,boxH,timeNs,65_000_000L);
    }

    Decision evaluate(float objLogit, float rawScore, int fgPixels,
                      float aimX, float aimY, float boxW, float boxH, long timeNs, long horizonNs) {
        if (state == FollowPoint.State.IDLE) {
            return new Decision(FollowPoint.State.IDLE, false, false, false,
                    0.5f, 0.5f, 0.5f, 0.5f, StoreAction.NONE, 0f);
        }

        float normIou = Math.max(0f, Math.min(1f, rawScore / SCORE_CEILING));
        boolean visible = objLogit > 0f && fgPixels >= minVisiblePixels();

        if (!visible) {
            rejectedFrames++;
            long elapsed = Math.max(0L, timeNs - lastSeenNs);
            if (elapsed > LOSS_GRACE_NS) {
                state = FollowPoint.State.SEARCHING;
            }
            return new Decision(state, false, false, false,
                    sentX, sentY, filteredX(), filteredY(), StoreAction.NONE, normIou);
        }

        boolean wasSearching = (state == FollowPoint.State.SEARCHING);
        float dtSec = Math.max(0.001f, (timeNs - lastSeenNs) / 1e9f);
        float predX = kalman.dampedPredictX(dtSec);
        float predY = kalman.dampedPredictY(dtSec);
        float motionDist = (float) Math.hypot(aimX - predX, aimY - predY);
        float boxDiag = (float) Math.hypot(trackW, trackH);
        float motionGate = Math.max(0.20f, 1.5f * boxDiag);

        // SAMURAI: reject sudden wild jumps onto a distant distractor during active lock
        // if object confidence is weak; accept freely if recovering from SEARCHING or high confidence.
        if (!wasSearching && motionDist > motionGate && objLogit < 2.2f) {
            rejectedFrames++;
            long elapsed = Math.max(0L, timeNs - lastSeenNs);
            if (elapsed > LOSS_GRACE_NS) {
                state = FollowPoint.State.SEARCHING;
            }
            return new Decision(state, false, false, false,
                    sentX, sentY, filteredX(), filteredY(), StoreAction.NONE, normIou);
        }

        // Valid target lock/re-acquisition -> tight Kalman update (EdgeTAM pixel centroid barely jitters)
        long edgeIntervalNs;
        float edgeDeadband, edgeLeadSec, edgeKalmanR, edgeMaxStep;
        switch (speed) {
            case SPORT -> {
                edgeIntervalNs = 0L; // True 30 Hz (every Live View frame)
                edgeDeadband = 0.003f;
                edgeLeadSec = 0f; // SportAim controls lead independently of overlay smoothing.
                edgeKalmanR = speed.kalmanR * 0.15f;
                edgeMaxStep = 1.00f;
            }
            case FAST -> {
                edgeIntervalNs = 10_000_000L; // Full 60+ Hz in Turbo H_MONI mode (never skips alternate frames)
                edgeDeadband = 0.004f;
                edgeLeadSec = 0.025f;
                edgeKalmanR = speed.kalmanR * 0.20f;
                edgeMaxStep = 0.45f;
            }
            case BALANCED -> {
                edgeIntervalNs = 30_000_000L;
                edgeDeadband = 0.008f;
                edgeLeadSec = 0.015f;
                edgeKalmanR = speed.kalmanR * 0.30f;
                edgeMaxStep = 0.22f;
            }
            default -> { // SMOOTH
                edgeIntervalNs = 65_000_000L;
                edgeDeadband = 0.014f;
                edgeLeadSec = 0.005f;
                edgeKalmanR = speed.kalmanR * 0.50f;
                edgeMaxStep = 0.10f;
            }
        }
        boolean sport = speed == FollowPoint.Speed.SPORT;
        if (!sport || wasSearching || !kalman.isInitialized()) sportAim.reset(aimX,aimY,timeNs);
        else sportAim.update(aimX,aimY,timeNs,boxW,boxH,horizonNs);
        if (wasSearching || !kalman.isInitialized()) {
            kalman.reset(aimX, aimY);
        } else {
            kalman.update(aimX, aimY, dtSec, speed.kalmanQ, edgeKalmanR);
        }
        lastSeenNs = lastEvalNs = timeNs;
        state = FollowPoint.State.LOCKED;
        trackW = 0.7f * trackW + 0.3f * Math.max(0.03f, boxW);
        trackH = 0.7f * trackH + 0.3f * Math.max(0.03f, boxH);

        // Decide SAMURAI + DAM4SAM memory admission:
        // Small/thin targets naturally have moderate SAM IoU (0.35-0.55) despite strong object_score_logits (+3..+6).
        StoreAction action = StoreAction.NONE;
        boolean qualityOk = (objLogit >= 1.5f && normIou >= 0.30f)
                || (objLogit >= 0.8f && normIou >= 0.50f);
        boolean samuraiPass = qualityOk
                && fgPixels >= minMemPixels()
                && (motionDist <= motionGate || (wasSearching && objLogit >= 2.0f && normIou >= 0.45f));

        if (samuraiPass) {
            framesSinceRam++;
            framesSinceDrm++;
            float areaRatio = baselineArea > 1f ? (fgPixels / baselineArea) : 1f;
            boolean drmReady = framesSinceDrm >= DRM_MIN_GAP
                    && (drmUpdates == 0 || timeNs - lastDrmCommitNs >= DRM_MIN_GAP_NS);
            boolean distractorStress = drmReady && (
                    (normIou < 0.82f && objLogit >= 1.5f)
                    || (areaRatio < 0.75f || areaRatio > 1.35f)
                    || (framesSinceDrm >= 25 && timeNs - lastDrmCommitNs >= 750_000_000L));
            boolean ramDue = wasSearching || ramUpdates == 0
                    || (framesSinceRam >= RAM_STRIDE && timeNs - lastRamCommitNs >= RAM_MIN_GAP_NS);
            if (distractorStress) {
                action = StoreAction.RAM_AND_DRM;
            } else if (ramDue) {
                action = StoreAction.RAM_ONLY;
            }
            // Smoothly update baseline area only on calm frames
            if (areaRatio >= 0.75f && areaRatio <= 1.35f) {
                baselineArea = 0.90f * baselineArea + 0.10f * fgPixels;
            }
        } else {
            rejectedFrames++;
        }

        // Compute snappy EdgeTAM AF emission (true 30 Hz + velocity lead cancels HTP/USB delay)
        boolean emitAf = false;
        if (wasSearching) {
            lastSentNs = timeNs;
            sentX = kalman.x();
            sentY = kalman.y();
            emitAf = true;
        } else if (timeNs - lastSentNs >= edgeIntervalNs) {
            float desiredX = sport ? sportAim.x : kalman.leadX(edgeLeadSec);
            float desiredY = sport ? sportAim.y : kalman.leadY(edgeLeadSec);
            float dx = desiredX - sentX;
            float dy = desiredY - sentY;
            float dist = (float) Math.hypot(dx, dy);
            if (dist >= edgeDeadband) {
                float nextX = desiredX;
                float nextY = desiredY;
                if (dist > edgeMaxStep) {
                    float s = edgeMaxStep / dist;
                    nextX = clamp01(sentX + dx * s);
                    nextY = clamp01(sentY + dy * s);
                }
                lastSentNs = timeNs;
                sentX = nextX;
                sentY = nextY;
                emitAf = true;
            }
        }

        return new Decision(state, true, wasSearching, emitAf,
                sentX, sentY, sport ? aimX : kalman.x(), sport ? aimY : kalman.y(), action, normIou);
    }

    /** Commits a memory-encoded frame into RAM (slots 3..4) and optionally DRM (slots 1..2). */
    void commitMemory(StoreAction action, float[] memFeat, float[] objPtr) {
        if (action == StoreAction.NONE) return;

        // Shift RAM slots left: slot 4 <- slot 5 <- slot 6 <- newest (t_pos=6)
        float[] recycledMem = memSlots[RAM_START];
        float[] recycledPtr = ptrSlots[RAM_START];
        for (int i = RAM_START; i < RAM_START + RAM_COUNT - 1; i++) {
            memSlots[i] = memSlots[i + 1];
            ptrSlots[i] = ptrSlots[i + 1];
            slotValid[i] = slotValid[i + 1];
            ptrValid[i] = ptrValid[i + 1];
        }
        int newest = RAM_START + RAM_COUNT - 1; // slot 4
        memSlots[newest] = recycledMem;
        ptrSlots[newest] = recycledPtr;
        System.arraycopy(memFeat, 0, memSlots[newest], 0, SLOT_FLOATS);
        System.arraycopy(objPtr, 0, ptrSlots[newest], 0, PTR_DIM);
        slotValid[newest] = true;
        ptrValid[newest] = true;
        framesSinceRam = 0;
        lastRamCommitNs = lastEvalNs;
        ramUpdates++;

        if (action == StoreAction.RAM_AND_DRM) {
            int drmSlot = DRM_START + (drmCursor % DRM_COUNT);
            drmCursor++;
            System.arraycopy(memFeat, 0, memSlots[drmSlot], 0, SLOT_FLOATS);
            System.arraycopy(objPtr, 0, ptrSlots[drmSlot], 0, PTR_DIM);
            slotValid[drmSlot] = true;
            ptrValid[drmSlot] = true;
            framesSinceDrm = 0;
            lastDrmCommitNs = lastEvalNs;
            drmUpdates++;
        }
    }

    /** The fast graph uses the anchor, latest DRM and latest RAM, in that order. */
    void packIntoBuffers(FloatBuffer memBuf, FloatBuffer ptrBuf,
                         FloatBuffer slotMaskBuf, FloatBuffer ptrMaskBuf) {
        memBuf.clear();
        ptrBuf.clear();
        slotMaskBuf.clear();
        ptrMaskBuf.clear();
        int count = slotMaskBuf.capacity();
        if (count != 3 && count != NUM_SLOTS) throw new IllegalArgumentException("slot count");
        int latestDrm = DRM_START + Math.max(0, drmCursor - 1) % DRM_COUNT;
        for (int i = 0; i < count; i++) {
            int s = count == NUM_SLOTS ? i : (i == 0 ? 0 : i == 1 ? latestDrm : NUM_SLOTS - 1);
            memBuf.put(memSlots[s], 0, SLOT_FLOATS);
            ptrBuf.put(ptrSlots[s], 0, PTR_DIM);
            slotMaskBuf.put(slotValid[s] ? 1.0f : 0.0f);
            ptrMaskBuf.put(ptrValid[s] ? 1.0f : 0.0f);
        }
        memBuf.rewind();
        ptrBuf.rewind();
        slotMaskBuf.rewind();
        ptrMaskBuf.rewind();
    }

    /** Predicted bounding box during SEARCHING state for dashed amber UI reticle. */
    Tracks.Box predictedBox(long timeNs) {
        if (state == FollowPoint.State.IDLE || !kalman.isInitialized()) return null;
        float dtSec = Math.max(0f, (timeNs - lastSeenNs) / 1e9f);
        return new Tracks.Box(0, 0f, kalman.dampedPredictX(dtSec), kalman.dampedPredictY(dtSec), trackW, trackH);
    }

    private static float clamp01(float v) {
        return Math.max(0f, Math.min(1f, v));
    }
}
