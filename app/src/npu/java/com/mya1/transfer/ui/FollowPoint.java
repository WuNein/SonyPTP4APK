package com.mya1.transfer.ui;

import java.util.Arrays;
import java.util.List;
import java.util.Map;

/**
 * Tracks an explicitly selected detection box with:
 * - 2D Constant-Velocity Kalman filter + user-adjustable AF tracking speed presets
 * - General-object Appearance Re-ID (spatial HSV/luminance histogram) to survive
 *   occlusions, crossing same-class subjects, and fast pans without hijacking bystanders.
 *
 * State machine:
 * - IDLE: No target selected (or explicitly cancelled by the user).
 * - LOCKED: Target actively tracked (holds S1; tolerates brief <=250ms flickers and seamless
 *   nearby ID handoffs without dropping S1; updates appearance EMA only when unoccluded).
 * - SEARCHING: Target missing >250ms (releases S1 so camera never focus-hunts empty background,
 *   and patiently waits without timing out to re-acquire the best same-class object — ranking
 *   appearance similarity + position/IoU + size + confidence across the full frame).
 *
 * All coordinates are normalized [0, 1] full-image coordinates.
 */
final class FollowPoint {
    enum State { IDLE, LOCKED, SEARCHING }

    /** Adjustable AF point tracking speed (cadence + Kalman responsiveness + slew rate). */
    enum Speed {
        SMOOTH("柔和", 120_000_000L, 0.018f, 1.5f, 0.0020f, 0.000f, 0.06f),
        BALANCED("均衡", 50_000_000L, 0.010f, 5.0f, 0.0008f, 0.010f, 0.18f),
        FAST("灵敏", 16_000_000L, 0.005f, 14.0f, 0.00025f, 0.018f, 0.40f),
        SPORT("极速", 0L, 0.003f, 24.0f, 0.00008f, 0.000f, 1.00f);

        final String label;
        final long sendIntervalNs;
        final float deadband;
        final float kalmanQ;
        final float kalmanR;
        final float leadSec;
        final float maxStep;

        Speed(String label, long sendIntervalNs, float deadband,
              float kalmanQ, float kalmanR, float leadSec, float maxStep) {
            this.label = label;
            this.sendIntervalNs = sendIntervalNs;
            this.deadband = deadband;
            this.kalmanQ = kalmanQ;
            this.kalmanR = kalmanR;
            this.leadSec = leadSec;
            this.maxStep = maxStep;
        }

        Speed next() {
            Speed[] all = values();
            return all[(ordinal() + 1) % all.length];
        }

        static Speed fromName(String name) {
            if (name != null) {
                for (Speed s : values()) {
                    if (s.name().equals(name)) return s;
                }
            }
            return FAST;
        }
    }

    static final long LOSS_GRACE_NS = 250_000_000L;

    private static final float REACQUIRE_MIN_SCORE = 0.25f;
    private static final float GRACE_HANDOFF_IOU = 0.25f;
    private static final float GRACE_HANDOFF_DIST = 0.16f;
    private static final float GRACE_MIN_APPEARANCE = 0.45f;
    private static final float STRONG_APPEARANCE_SIM = 0.72f;
    private static final float WEAK_APPEARANCE_SIM = 0.45f;
    private static final float IMMEDIATE_REACQUIRE_IOU = 0.15f;
    private static final float IMMEDIATE_REACQUIRE_DIST = 0.28f;
    private static final float OCCLUSION_IOU_GATE = 0.10f;
    private static final float TEMPLATE_EMA_ALPHA = 0.10f;
    private static final long CANDIDATE_GAP_NS = 350_000_000L;

    private final KalmanPoint kalman = new KalmanPoint();
    private final SportAim sportAim = new SportAim();
    private Speed speed = Speed.FAST;
    private State state = State.IDLE;
    private int id;
    private int label;
    private long lastSeen;
    private long lastSent;

    private float trackW, trackH;
    private float sentX, sentY;

    // Appearance Re-ID template (updated via EMA only when cleanly unoccluded)
    private float[] appearanceTemplate;
    private float lastReacquireSim = -1f;

    // Debounce for far or low-appearance re-acquisition under a new track ID
    private int candidateId;
    private int candidateHits;
    private long candidateSeenNs;

    private boolean justReacquired;

    Speed speed() { return speed; }
    void setSpeed(Speed s) { if (s != null) speed = s; }

    State state() { return state; }
    boolean active() { return state != State.IDLE; }
    boolean holdAf() { return state == State.LOCKED; }
    int id() { return state == State.LOCKED ? id : 0; }
    int label() { return label; }
    boolean hasExactId(List<Tracks.Mark> marks) {
        if (state == State.IDLE || marks == null) return false;
        for (var mark : marks) {
            if (mark.id() == id && mark.box().label() == label) return true;
        }
        return false;
    }
    boolean justReacquired() { return justReacquired; }
    boolean hasAppearance() { return appearanceTemplate != null; }
    float lastReacquireSimilarity() { return lastReacquireSim; }
    float filteredX() { return kalman.isInitialized() ? kalman.x() : sentX; }
    float filteredY() { return kalman.isInitialized() ? kalman.y() : sentY; }

    void clear() {
        state = State.IDLE;
        id = 0;
        label = 0;
        lastSeen = 0;
        lastSent = 0;
        appearanceTemplate = null;
        lastReacquireSim = -1f;
        kalman.clear();
        resetCandidate();
        justReacquired = false;
    }

    private void resetCandidate() {
        candidateId = 0;
        candidateHits = 0;
        candidateSeenNs = 0;
    }

    Tracks.Box select(List<Tracks.Mark> marks, float px, float py, long time) {
        return select(marks, null, px, py, time);
    }

    Tracks.Box select(List<Tracks.Mark> marks, Map<Integer, float[]> descriptors, float px, float py, long time) {
        clear();
        Tracks.Box best = null;
        int bestId = 0;
        for (var mark : marks) {
            var b = mark.box();
            if (Math.abs(b.x() - px) > b.w() / 2f || Math.abs(b.y() - py) > b.h() / 2f) continue;
            if (best != null && best.w() * best.h() <= b.w() * b.h()) continue;
            bestId = mark.id();
            best = b;
        }
        if (best != null) {
            state = State.LOCKED;
            id = bestId;
            label = best.label();
            lastSeen = lastSent = time;
            kalman.reset(best.x(), best.y());
            sportAim.reset(best.x(), best.y(), time);
            sentX = best.x();
            sentY = best.y();
            trackW = best.w();
            trackH = best.h();
            float[] desc = descriptors != null ? descriptors.get(bestId) : null;
            if (desc != null && desc.length == AppearanceDescriptor.DIM) {
                appearanceTemplate = Arrays.copyOf(desc, desc.length);
            }
        }
        return best;
    }

    Tracks.Box update(List<Tracks.Mark> marks, long time) {
        return update(marks, null, time, 65_000_000L);
    }

    Tracks.Box update(List<Tracks.Mark> marks, Map<Integer, float[]> descriptors, long time) {
        return update(marks, descriptors, time, 65_000_000L);
    }

    /**
     * Advances Kalman/SportAim + Appearance-Re-ID tracking state for the latest detection frame.
     * Returns a Box with smoothed/predicted coordinates when an AF update should be sent.
     */
    Tracks.Box update(List<Tracks.Mark> marks, Map<Integer, float[]> descriptors, long time, long horizonNs) {
        justReacquired = false;
        if (state == State.IDLE) return null;

        long elapsed = Math.max(0L, time - lastSeen);

        // 1. Primary path: exact track-ID match with same class
        for (var mark : marks) {
            var b = mark.box();
            if (mark.id() != id || b.label() != label) continue;
            boolean wasSearching = (state == State.SEARCHING);
            updateFilter(b, time, wasSearching, horizonNs);
            maybeUpdateAppearance(marks, mark, descriptors);
            state = State.LOCKED;
            resetCandidate();
            if (wasSearching) {
                justReacquired = true;
                return emitImmediate(b, time);
            }
            return emitFilteredIfReady(b, time);
        }

        // 2. Exact ID missing: after brief flicker grace (>250ms), enter SEARCHING (releases S1!)
        if (elapsed > LOSS_GRACE_NS && state == State.LOCKED) {
            state = State.SEARCHING;
        }

        // 3. Re-acquire best same-class object using Appearance Re-ID + position/IoU + size:
        Tracks.Mark reacquired = tryReacquire(marks, descriptors, time);
        if (reacquired != null) {
            var b = reacquired.box();
            boolean wasSearching = (state == State.SEARCHING);
            id = reacquired.id();
            updateFilter(b, time, true, horizonNs);
            // If we fell back to a new same-class object with low similarity, adopt its appearance
            // gradually; if high similarity, keep strong template memory.
            float[] desc = descriptors != null ? descriptors.get(reacquired.id()) : null;
            if (desc != null && desc.length == AppearanceDescriptor.DIM) {
                if (appearanceTemplate == null) {
                    appearanceTemplate = Arrays.copyOf(desc, desc.length);
                } else if (lastReacquireSim >= 0f && lastReacquireSim < WEAK_APPEARANCE_SIM) {
                    AppearanceDescriptor.blendInPlace(appearanceTemplate, desc, 0.35f);
                } else if (!hasOverlappingSameClass(marks, reacquired)) {
                    AppearanceDescriptor.blendInPlace(appearanceTemplate, desc, TEMPLATE_EMA_ALPHA);
                }
            }
            state = State.LOCKED;
            resetCandidate();
            justReacquired = wasSearching;
            return emitImmediate(b, time);
        }

        return null;
    }

    /** Updates the appearance template off the AF critical path (after AF has already been emitted). */
    void refreshAppearance(List<Tracks.Mark> marks, Map<Integer, float[]> descriptors) {
        if (state != State.LOCKED || marks == null || descriptors == null) return;
        for (var mark : marks) {
            if (mark.id() == id && mark.box().label() == label) {
                maybeUpdateAppearance(marks, mark, descriptors);
                return;
            }
        }
    }

    /** Kalman-predicted reference box where the tracker last saw / expects the subject. */
    Tracks.Box predictedBox(long time) {
        if (state == State.IDLE || !kalman.isInitialized()) return null;
        float dtSec = Math.max(0f, (time - lastSeen) / 1e9f);
        float px = kalman.dampedPredictX(dtSec);
        float py = kalman.dampedPredictY(dtSec);
        return new Tracks.Box(label, 0f, px, py, trackW, trackH);
    }

    private void maybeUpdateAppearance(List<Tracks.Mark> marks, Tracks.Mark current,
                                       Map<Integer, float[]> descriptors) {
        if (descriptors == null) return;
        float[] desc = descriptors.get(current.id());
        if (desc == null || desc.length != AppearanceDescriptor.DIM) return;
        // Never update template while another same-class object overlaps us (occlusion protection)
        if (hasOverlappingSameClass(marks, current)) return;
        if (appearanceTemplate == null) {
            appearanceTemplate = Arrays.copyOf(desc, desc.length);
        } else {
            AppearanceDescriptor.blendInPlace(appearanceTemplate, desc, TEMPLATE_EMA_ALPHA);
        }
    }

    private boolean hasOverlappingSameClass(List<Tracks.Mark> marks, Tracks.Mark current) {
        var box = current.box();
        for (var other : marks) {
            if (other.id() == current.id()) continue;
            var ob = other.box();
            if (ob.label() == box.label() && box.iou(ob) >= OCCLUSION_IOU_GATE) {
                return true;
            }
        }
        return false;
    }

    /** Immediate snap emission for initial lock or post-loss re-acquisition. */
    private Tracks.Box emitImmediate(Tracks.Box raw, long time) {
        lastSent = time;
        sentX = kalman.x();
        sentY = kalman.y();
        return new Tracks.Box(raw.label(), raw.score(), sentX, sentY, raw.w(), raw.h());
    }

    /** Kalman/SportAim filtered, velocity-compensated, slew-rate limited AF point emission. */
    private Tracks.Box emitFilteredIfReady(Tracks.Box raw, long time) {
        if (time - lastSent < speed.sendIntervalNs) return null;

        boolean sport = speed == Speed.SPORT;
        float desiredX = sport ? sportAim.x : kalman.leadX(speed.leadSec);
        float desiredY = sport ? sportAim.y : kalman.leadY(speed.leadSec);
        float dx = desiredX - sentX;
        float dy = desiredY - sentY;
        float dist = (float) Math.hypot(dx, dy);
        if (dist < speed.deadband) return null;

        float nextX = desiredX;
        float nextY = desiredY;
        if (dist > speed.maxStep) {
            float scale = speed.maxStep / dist;
            nextX = clamp01(sentX + dx * scale);
            nextY = clamp01(sentY + dy * scale);
        }
        lastSent = time;
        sentX = nextX;
        sentY = nextY;
        return new Tracks.Box(raw.label(), raw.score(), sentX, sentY, raw.w(), raw.h());
    }

    private void updateFilter(Tracks.Box b, long time, boolean resetFilter, long horizonNs) {
        boolean sport = speed == Speed.SPORT;
        if (!sport || resetFilter || !kalman.isInitialized()) {
            sportAim.reset(b.x(), b.y(), time);
        } else {
            sportAim.update(b.x(), b.y(), time, b.w(), b.h(), horizonNs);
        }
        if (resetFilter || !kalman.isInitialized()) {
            kalman.reset(b.x(), b.y());
        } else {
            float dtSec = Math.max(0.001f, (time - lastSeen) / 1e9f);
            kalman.update(b.x(), b.y(), dtSec, speed.kalmanQ, speed.kalmanR);
        }
        lastSeen = time;
        trackW = 0.7f * trackW + 0.3f * b.w();
        trackH = 0.7f * trackH + 0.3f * b.h();
    }

    private Tracks.Mark tryReacquire(List<Tracks.Mark> marks, Map<Integer, float[]> descriptors, long time) {
        if (marks.isEmpty()) {
            resetCandidate();
            return null;
        }
        Tracks.Box ref = predictedBox(time);
        if (ref == null) return null;
        boolean inGrace = (state == State.LOCKED);
        float refArea = Math.max(1e-5f, trackW * trackH);

        Tracks.Mark bestMark = null;
        float bestScore = -Float.MAX_VALUE;
        float bestDist = Float.MAX_VALUE;
        float bestIou = 0f;
        float bestSim = -1f;

        for (var mark : marks) {
            if (mark.id() == id) continue;
            var b = mark.box();
            if (b.label() != label || b.score() < REACQUIRE_MIN_SCORE) continue;

            float dist = (float) Math.hypot(b.x() - ref.x(), b.y() - ref.y());
            float iou = ref.iou(b);
            float[] candDesc = descriptors != null ? descriptors.get(mark.id()) : null;
            float appSim = (appearanceTemplate != null && candDesc != null)
                    ? AppearanceDescriptor.similarity(appearanceTemplate, candDesc)
                    : -1f;

            if (inGrace) {
                if (iou < GRACE_HANDOFF_IOU && dist > GRACE_HANDOFF_DIST) continue;
                // During brief grace, refuse seamless S1 handoff to a visually dissimilar bystander
                if (appSim >= 0f && appSim < GRACE_MIN_APPEARANCE) continue;
            }

            float proxScore = Math.max(0f, 1.42f - dist) / 1.42f;
            float areaRatio = (b.w() * b.h()) / refArea;
            float sizeScore = Math.min(areaRatio, 1f / Math.max(1e-4f, areaRatio));
            float combined = appSim >= 0f
                    ? iou * 1.1f + proxScore * 0.9f + appSim * 1.8f + sizeScore * 0.25f + b.score() * 0.15f
                    : iou * 1.4f + proxScore * 1.2f + sizeScore * 0.25f + b.score() * 0.15f;

            if (combined > bestScore) {
                bestScore = combined;
                bestMark = mark;
                bestDist = dist;
                bestIou = iou;
                bestSim = appSim;
            }
        }

        if (bestMark == null) {
            resetCandidate();
            return null;
        }

        lastReacquireSim = bestSim;

        // Determine required consecutive confirmation frames:
        // - Strong appearance match (>= 0.72): instant 1-frame snap anywhere in the frame!
        // - Nearby & not visually contradictory: instant 1-frame snap
        // - Low appearance similarity (< 0.45): require 3 consistent frames so we give the real
        //   subject a moment to emerge from occlusion before falling back to a different same-class subject
        // - Far away without strong appearance confirmation: require 2 consistent frames
        int requiredHits;
        if (bestSim >= STRONG_APPEARANCE_SIM) {
            requiredHits = 1;
        } else if ((bestIou >= IMMEDIATE_REACQUIRE_IOU || bestDist <= IMMEDIATE_REACQUIRE_DIST)
                && (bestSim < 0f || bestSim >= WEAK_APPEARANCE_SIM)) {
            requiredHits = 1;
        } else if (bestSim >= 0f && bestSim < WEAK_APPEARANCE_SIM) {
            requiredHits = 3;
        } else {
            requiredHits = 2;
        }

        if (requiredHits == 1) {
            return bestMark;
        }

        if (bestMark.id() == candidateId && time - candidateSeenNs <= CANDIDATE_GAP_NS) {
            candidateHits++;
        } else {
            candidateId = bestMark.id();
            candidateHits = 1;
        }
        candidateSeenNs = time;
        return candidateHits >= requiredHits ? bestMark : null;
    }

    private static float clamp01(float v) {
        return Math.max(0f, Math.min(1f, v));
    }
}
