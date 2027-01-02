package com.mya1.transfer.ui;

import java.nio.FloatBuffer;
import java.util.Random;
import org.junit.Test;
import static org.junit.Assert.*;

public class MaskAnchorTest {
    private static final int W = 768, H = 512, MW = W/4, MH = H/4;
    private final MaskAnchor anchor = new MaskAnchor();
    private final FloatBuffer rgb = FloatBuffer.allocate(3*W*H);
    private final FloatBuffer masks = FloatBuffer.allocate(3*MW*MH);

    private float[] stats(int x, int y) {
        return new float[]{900,(x+.5f)/W,(y+.5f)/H,.1f,.1f,.9f,.9f};
    }

    private void paint(int cx, int cy, int seed) {
        Random r = new Random(seed);
        for (int j=-35; j<=35; j++) {
            for (int i=-35; i<=35; i++) {
                rgb.put(W*H+(cy+j)*W+cx+i,r.nextFloat());
            }
        }
        for(int j=0;j<MW*MH;j++) masks.put(2*MW*MH+j,1f);
    }

    @Test public void followsTextureWithoutSmoothingTranslation() {
        paint(250,200,91);
        rgb.position(12);
        anchor.seed(rgb,masks,2,stats(250,200));
        paint(380,265,91);
        float[] measurement=stats(390,253);
        assertTrue(anchor.refine(rgb,masks,2,measurement,35_000_000L));
        assertEquals(stats(380,265)[1],measurement[1],.00001f);
        assertEquals(stats(380,265)[2],measurement[2],.00001f);
        assertEquals(12,rgb.position());
        // New foreground geometry excludes the original texture.
        assertFalse(anchor.refine(rgb,masks,0,stats(390,253),50_000_000L));
        anchor.clear();
        assertFalse(anchor.refine(rgb,masks,2,stats(390,253),60_000_000L));
    }

    @Test public void ignoresBlankAreasEdgesAndAbsentFrames() {
        paint(250,200,91);
        anchor.seed(rgb,masks,2,stats(250,200));
        assertFalse(anchor.refine(rgb,masks,2,stats(10,500),10L));
        float[] empty=stats(250,200);
        empty[0]=0;
        assertFalse(anchor.refine(rgb,masks,2,empty,20L));
        assertFalse(anchor.refine(rgb,masks,2,stats(600,200),30L));
        anchor.seed(rgb,masks,2,stats(600,200));
        assertFalse(anchor.refine(rgb,masks,2,stats(250,200),40L));
    }

    @Test public void reacquisitionReplacesOldTemplate() {
        paint(250,200,91);
        anchor.seed(rgb,masks,2,stats(250,200));
        paint(400,300,12);
        assertFalse(anchor.refine(rgb,masks,2,stats(400,300),10L));
        anchor.seed(rgb,masks,2,stats(400,300));
        float[] measurement=stats(398,310);
        assertTrue(anchor.refine(rgb,masks,2,measurement,20L));
        assertEquals(stats(400,300)[2],measurement[2],.00001f);
    }

    @Test public void earlyMatchUsesTheNewImageAndRejectsMissingTexture() {
        paint(250,200,91);
        anchor.seed(rgb,masks,2,stats(250,200));
        paint(262,192,91);
        float[] point=stats(250,200);
        assertTrue(anchor.locate(rgb,point));
        assertEquals(stats(262,192)[1],point[1],.00001f);
        assertEquals(stats(262,192)[2],point[2],.00001f);
        paint(262,192,112);
        assertFalse(anchor.locate(rgb,point));
        anchor.clear();
        assertFalse(anchor.locate(rgb,point));
    }
}
