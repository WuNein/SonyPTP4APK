package com.mya1.transfer.ui;

/**
 * Lightweight 2D constant-velocity Kalman filter for smoothing normalized [0, 1] AF coordinates.
 *
 * Each axis independently tracks state [pos, vel] with a 2x2 error covariance matrix:
 *   x_k = F * x_{k-1},  F = [1, dt; 0, 1]
 *   P_k = F * P_{k-1} * F^T + Q(dt, q)
 *   K_k = P_k * H^T / (H * P_k * H^T + R),  H = [1, 0]
 */
final class KalmanPoint {
    private static final float MAX_VEL = 2.5f;
    private static final float MAX_DT_SEC = 0.25f;

    private final Axis ax = new Axis();
    private final Axis ay = new Axis();
    private boolean initialized;

    boolean isInitialized() { return initialized; }

    void clear() {
        initialized = false;
        ax.clear();
        ay.clear();
    }

    void reset(float x, float y) {
        ax.reset(clamp01(x));
        ay.reset(clamp01(y));
        initialized = true;
    }

    /** Predicts and updates with a new raw detector measurement (measX, measY) after dtSec. */
    void update(float measX, float measY, float dtSec, float processQ, float measR) {
        float x = clamp01(measX);
        float y = clamp01(measY);
        if (!initialized) {
            reset(x, y);
            return;
        }
        float dt = Math.max(0.001f, Math.min(MAX_DT_SEC, dtSec));
        ax.predict(dt, processQ);
        ay.predict(dt, processQ);
        ax.correct(x, measR);
        ay.correct(y, measR);
    }

    float x() { return ax.p; }
    float y() { return ay.p; }
    float vx() { return ax.v; }
    float vy() { return ay.v; }

    /** Latency-compensated lead position (clamped to frame bounds). */
    float leadX(float leadSec) {
        if (!initialized || leadSec <= 0f) return ax.p;
        return clamp01(ax.p + ax.v * leadSec);
    }

    float leadY(float leadSec) {
        if (!initialized || leadSec <= 0f) return ay.p;
        return clamp01(ay.p + ay.v * leadSec);
    }

    /** Damped open-loop prediction during target occlusion (dtSec since last seen). */
    float dampedPredictX(float dtSec) {
        if (!initialized) return 0.5f;
        float eff = Math.min(Math.max(0f, dtSec), MAX_DT_SEC) * 0.65f;
        return clamp01(ax.p + ax.v * eff);
    }

    float dampedPredictY(float dtSec) {
        if (!initialized) return 0.5f;
        float eff = Math.min(Math.max(0f, dtSec), MAX_DT_SEC) * 0.65f;
        return clamp01(ay.p + ay.v * eff);
    }

    private static final class Axis {
        float p, v;
        float p00, p01, p11;

        void clear() {
            p = v = 0f;
            p00 = p01 = p11 = 0f;
        }

        void reset(float pos) {
            p = pos;
            v = 0f;
            p00 = 0.0025f;
            p01 = 0f;
            p11 = 0.5f;
        }

        void predict(float dt, float q) {
            p = clamp01(p + v * dt);
            float dt2 = dt * dt;
            float dt3 = dt2 * dt;
            float dt4 = dt2 * dt2;

            // F * P * F^T + Q (piecewise white-noise acceleration model)
            float np00 = p00 + 2f * dt * p01 + dt2 * p11 + 0.25f * dt4 * q;
            float np01 = p01 + dt * p11 + 0.5f * dt3 * q;
            float np11 = p11 + dt2 * q;

            p00 = np00;
            p01 = np01;
            p11 = np11;
        }

        void correct(float z, float r) {
            float y = z - p;
            float s = p00 + Math.max(1e-6f, r);
            float k0 = p00 / s;
            float k1 = p01 / s;

            p = clamp01(p + k0 * y);
            v = clamp(v + k1 * y, -MAX_VEL, MAX_VEL);

            float oneMinusK0 = 1f - k0;
            float np00 = oneMinusK0 * p00;
            float np01 = oneMinusK0 * p01;
            float np11 = Math.max(1e-6f, p11 - k1 * p01);
            p00 = Math.max(1e-6f, np00);
            p01 = np01;
            p11 = np11;
        }
    }

    private static float clamp01(float v) {
        return clamp(v, 0f, 1f);
    }

    private static float clamp(float v, float lo, float hi) {
        return Math.max(lo, Math.min(hi, v));
    }
}
