package com.mya1.transfer.ui;

import org.junit.Test;
import static org.junit.Assert.*;

public class KalmanPointTest {

    @Test public void smoothsStationaryJitter() {
        KalmanPoint kf = new KalmanPoint();
        kf.reset(0.50f, 0.50f);
        float maxDev = 0f;
        for (int i = 0; i < 20; i++) {
            float noisy = 0.50f + (i % 2 == 0 ? 0.025f : -0.025f);
            kf.update(noisy, 0.50f, 0.033f, 1.0f, 0.0025f);
            maxDev = Math.max(maxDev, Math.abs(kf.x() - 0.50f));
        }
        assertTrue("Kalman should heavily damp ±0.025 jitter, got maxDev=" + maxDev, maxDev < 0.015f);
    }

    @Test public void tracksConstantVelocityAndPredictsLead() {
        KalmanPoint kf = new KalmanPoint();
        kf.reset(0.10f, 0.50f);
        float dt = 0.033f;
        float speed = 0.60f; // 0.60 normalized units per sec
        for (int i = 1; i <= 20; i++) {
            float trueX = 0.10f + speed * (i * dt);
            kf.update(trueX, 0.50f, dt, 18.0f, 0.00015f);
        }
        float expectedX = 0.10f + speed * (20 * dt);
        assertEquals(expectedX, kf.x(), 0.015f);
        assertTrue("Velocity estimate should converge near 0.60, got " + kf.vx(), kf.vx() > 0.45f && kf.vx() < 0.75f);
        assertTrue("Lead should project slightly ahead of current x", kf.leadX(0.035f) > kf.x());
    }
}
