package com.mya1.transfer.ui;

import org.junit.Test;
import static org.junit.Assert.*;

public class AppearanceDescriptorTest {

    private static int[] solidImage(int w, int h, int topColor, int midColor, int botColor) {
        int[] px = new int[w * h];
        for (int y = 0; y < h; y++) {
            int col = (y < h / 3) ? topColor : (y < 2 * h / 3) ? midColor : botColor;
            for (int x = 0; x < w; x++) {
                px[y * w + x] = col;
            }
        }
        return px;
    }

    @Test
    public void identicalSubjectHasNearPerfectSimilarity() {
        int[] img = solidImage(100, 100, 0xFFE53935, 0xFF1E88E5, 0xFF212121);
        Tracks.Box box = new Tracks.Box(0, 0.9f, 0.5f, 0.5f, 0.8f, 0.8f);
        float[] a = AppearanceDescriptor.extractFromArgb(img, 100, 100, box);
        float[] b = AppearanceDescriptor.extractFromArgb(img, 100, 100, box);
        assertNotNull(a);
        assertEquals(AppearanceDescriptor.DIM, a.length);
        assertEquals(1.0f, AppearanceDescriptor.similarity(a, b), 1e-4f);
    }

    @Test
    public void distinguishesDifferentColorsAndVerticalLayouts() {
        Tracks.Box box = new Tracks.Box(0, 0.9f, 0.5f, 0.5f, 0.8f, 0.8f);
        // Red car vs Blue car
        int[] redCar = solidImage(100, 100, 0xFFE53935, 0xFFD32F2F, 0xFF333333);
        int[] blueCar = solidImage(100, 100, 0xFF1E88E5, 0xFF1565C0, 0xFF333333);
        float[] dRed = AppearanceDescriptor.extractFromArgb(redCar, 100, 100, box);
        float[] dBlue = AppearanceDescriptor.extractFromArgb(blueCar, 100, 100, box);
        float simRedBlue = AppearanceDescriptor.similarity(dRed, dBlue);
        assertTrue("Red vs Blue car should have low similarity, got " + simRedBlue, simRedBlue < 0.45f);

        // White shirt + black pants vs Black shirt + white pants (spatial bands discriminate!)
        int[] whiteOverBlack = new int[100 * 100];
        int[] blackOverWhite = new int[100 * 100];
        for (int y = 0; y < 100; y++) {
            int c1 = (y < 50) ? 0xFFF5F5F5 : 0xFF1A1A1A;
            int c2 = (y < 50) ? 0xFF1A1A1A : 0xFFF5F5F5;
            for (int x = 0; x < 100; x++) {
                whiteOverBlack[y * 100 + x] = c1;
                blackOverWhite[y * 100 + x] = c2;
            }
        }
        float[] dWB = AppearanceDescriptor.extractFromArgb(whiteOverBlack, 100, 100, box);
        float[] dBW = AppearanceDescriptor.extractFromArgb(blackOverWhite, 100, 100, box);
        float simFlipped = AppearanceDescriptor.similarity(dWB, dBW);
        assertTrue("Flipped spatial colors should drop similarity < 0.60, got " + simFlipped, simFlipped < 0.60f);
    }

    @Test
    public void emaBlendConvergesSmoothlyAndStaysNormalized() {
        Tracks.Box box = new Tracks.Box(0, 0.9f, 0.5f, 0.5f, 0.8f, 0.8f);
        float[] tpl = AppearanceDescriptor.extractFromArgb(
                solidImage(60, 60, 0xFFE53935, 0xFFE53935, 0xFFE53935), 60, 60, box);
        float[] fresh = AppearanceDescriptor.extractFromArgb(
                solidImage(60, 60, 0xFFFB8C00, 0xFFFB8C00, 0xFFFB8C00), 60, 60, box);
        float simBefore = AppearanceDescriptor.similarity(tpl, fresh);
        AppearanceDescriptor.blendInPlace(tpl, fresh, 0.25f);
        float simAfter = AppearanceDescriptor.similarity(tpl, fresh);
        assertTrue("Blending should increase similarity toward fresh observation", simAfter > simBefore);

        // Verify each band still sums to ~1.0
        for (int b = 0; b < AppearanceDescriptor.BANDS; b++) {
            float sum = 0f;
            for (int i = 0; i < AppearanceDescriptor.BINS_PER_BAND; i++) {
                sum += tpl[b * AppearanceDescriptor.BINS_PER_BAND + i];
            }
            assertEquals(1f, sum, 1e-4f);
        }
    }
}
