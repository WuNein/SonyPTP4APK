package com.mya1.transfer.ui;

import com.mya1.transfer.ptp.SonyRemoteControl.JpegSlice;
import org.junit.Test;
import static org.junit.Assert.*;

public class JpegBandsTest {
    private final byte[] data={9,9,-1,-40, -1,-64,0,17,8,2,-88,4,0,3,1,34,0,2,17,1,3,17,1,
            -1,-35,0,4,0,64, -1,-38,0,12,3,1,0,2,17,3,17,0,63,0};
    private JpegBands.Header parse() { return JpegBands.inspect(new JpegSlice(data,2,data.length-2)); }

    @Test public void recognizesOnlyWholeMcuRows() {
        assertEquals(1024,parse().width());
        assertEquals(680,parse().height());
        assertEquals(16,parse().bandHeight());
        data[28]=63;
        assertEquals(0,parse().bandHeight());
        data[28]=0;
        assertEquals(0,parse().bandHeight());
    }

    @Test public void rejectsTruncatedAndProgressiveHeaders() {
        for (int i=0;i<data.length-2;i++) assertNull(JpegBands.inspect(new JpegSlice(data,2,i)));
        data[5]=(byte)0xc2;
        assertNull(parse());
    }

    @Test public void metadataOffsetChangesDoNotRestartTrial() {
        var original=parse();
        var moved=new JpegBands.Header(1024,680,0x22,64,42,340);
        assertTrue(original.sameFormat(moved));
        assertFalse(original.sameFormat(null));
        data[28]=0;
        assertFalse(original.sameFormat(parse()));
    }

    private JpegTrial run(int median,int tail) {
        JpegTrial t=new JpegTrial();
        int bands=0;
        for (int i=0;i<240;i++) {
            if (t.useCandidate()) t.record(++bands%10==0 ? tail : median);
            else t.record(100);
        }
        assertEquals(120,bands);
        assertTrue(t.finished());
        return t;
    }
    @Test public void requiresMedianGainAndNoTailRegression() {
        assertTrue(run(80,100).useCandidate());
        assertTrue(run(80,100).summary("原生单线程").endsWith("采用原生单线程"));
        assertTrue(run(80,110).summary("分块").endsWith("采用常规"));
        assertFalse(run(80,110).useCandidate());
        assertFalse(run(97,98).useCandidate());
    }
}
