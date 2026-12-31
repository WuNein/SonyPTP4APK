package com.mya1.transfer.ui;

import java.util.List;
import org.junit.Test;
import static org.junit.Assert.*;

public class TracksTest {
    private Tracks.Box box(int label,float score,float x) {
        return new Tracks.Box(label,score,x,.4f,.1f,.1f);
    }

    @Test public void centerCropRestoresOriginalPreviewCoordinates() {
        var data = java.nio.FloatBuffer.wrap(new float[]{
            0,.95f,240,160,48,32, 1,.9f,12,8,24,16, 2,.85f,468,312,24,16});
        var boxes = Tracks.decode(data,3,512,340,480,320);
        assertEquals(3,boxes.size());
        assertEquals(.5f,boxes.get(0).x(),.0001f);
        assertEquals(.5f,boxes.get(0).y(),.0001f);
        assertEquals(48f/512,boxes.get(0).w(),.0001f);
        assertEquals(32f/340,boxes.get(0).h(),.0001f);
        assertEquals(28f/512,boxes.get(1).x(),.0001f);
        assertEquals(18f/340,boxes.get(1).y(),.0001f);
        assertEquals(484f/512,boxes.get(2).x(),.0001f);
        assertEquals(322f/340,boxes.get(2).y(),.0001f);
    }

    @Test public void centerPortraitHasSidePaddingAndVerticalCrop() {
        var data = java.nio.FloatBuffer.wrap(new float[]{
            0,.95f,20,100,12,10, 0,.90f,190,0,20,20});
        var boxes = Tracks.decode(data,2,200,340,480,320);
        assertEquals(1,boxes.size());
        assertEquals(.25f,boxes.get(0).x(),.0001f);
        assertEquals(10f/340,boxes.get(0).y(),.0001f);
    }

    @Test public void classAwareNmsAndPadding() {
        var data = java.nio.FloatBuffer.wrap(new float[]{
            0,.9f,320,144,64,32, 0,.8f,320,144,64,32, 1,.7f,320,144,64,32});
        var boxes = Tracks.decode(data,3,640,320);
        assertEquals(2,boxes.size());
        assertEquals(.25f,boxes.get(0).y(),.001f);
        assertEquals(.10f,boxes.get(0).h(),.001f);
    }

    @Test public void portraitPaddingAndClipping() {
        var data = java.nio.FloatBuffer.wrap(new float[]{
            0,.9f,208,224,112,224, 1,.9f,60,224,60,96});
        var boxes = Tracks.decode(data,2,224,448);
        assertEquals(1,boxes.size());
        assertEquals(.125f,boxes.get(0).x(),.001f);
        assertEquals(.25f,boxes.get(0).w(),.001f);
        assertEquals(.50f,boxes.get(0).h(),.001f);
    }

    @Test public void fullA1FrameMapsBackToSensorBounds() {
        var data = java.nio.FloatBuffer.wrap(new float[]{14,.9f,320,224,640,425});
        var box = Tracks.decode(data,1,640,425).get(0);
        assertEquals(.5f,box.y(),.001f);
        assertEquals(1,box.h(),.001f);
        assertEquals(1,box.w(),.001f);
    }

    @Test public void briefDropoutAndExpiry() {
        Tracks t = new Tracks();
        assertTrue(t.update(List.of(box(0,.2f,.1f)),0).isEmpty());
        int id = t.update(List.of(box(0,.8f,.1f)),10).get(0).id();
        t.update(List.of(),60);
        assertEquals(id,t.update(List.of(box(0,.25f,.13f)),100).get(0).id());
        assertNotEquals(id,t.update(List.of(box(0,.8f,.13f)),501).get(0).id());
    }

    @Test public void oppositeMotionKeepsIdsAcrossOrderChange() {
        Tracks t = new Tracks();
        for (int i=0;i<8;i++) {
            var a = box(0,.9f,.3f+i*.06f);
            var b = box(0,.9f,.7f-i*.06f);
            var r = t.update(i%2==0 ? List.of(a,b) : List.of(b,a),50L*i);
            assertEquals(1,r.get(i%2).id());
            assertEquals(2,r.get(1-i%2).id());
        }
    }
}
