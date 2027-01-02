package com.mya1.transfer.ui;

import com.mya1.transfer.ptp.SonyRemoteControl.JpegSlice;
import android.util.Log;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import java.nio.ByteBuffer;
import java.util.Arrays;
import java.util.Locale;

// Diagnostic APK only. No image data is written to storage.
final class PlaneTrial {
    static { System.loadLibrary("planes"); }
    private static native boolean run(byte[] src,int offset,int length,ByteBuffer scratch,int index,long[] times);
    private ByteBuffer scratch;
    private final long[] t = new long[6];
    private final long[][] samples = new long[8][180];
    private int index=-32, skip, max;
    private long diffs, bytes;
    private final BitmapFactory.Options normal=new BitmapFactory.Options();
    private final BitmapFactory.Options reuse=new BitmapFactory.Options();
    private int poolIndex=-12, errors;
    private final long[][] allocations=new long[2][120];

    // Both bitmaps are private to this trial, never displayed or sent to inference.
    private void bitmapPair(JpegSlice jpeg) {
        if (reuse.inBitmap==null) {
            reuse.inBitmap=Bitmap.createBitmap(1024,680,Bitmap.Config.ARGB_8888);
            reuse.inMutable=true;
        }
        Bitmap fresh=null, pooled=null;
        int i=poolIndex++;
        for(int pass=0;pass<2;pass++) {
            int which=pass^(i&1);
            long start=System.nanoTime();
            Bitmap result=BitmapFactory.decodeByteArray(jpeg.data(),jpeg.offset(),jpeg.length(),
                    which==0?normal:reuse);
            long duration=System.nanoTime()-start;
            if(i>=0) allocations[which][i]=duration;
            if(which==0) fresh=result;
            else pooled=result;
        }
        if(fresh==null || pooled!=reuse.inBitmap || !fresh.sameAs(pooled)) errors++;
        if(fresh!=null) fresh.recycle();
        if(poolIndex==120) {
            for(long[] a:allocations) Arrays.sort(a);
            Log.i("PlaneTrial",String.format(Locale.US,
                    "Bitmap n=120 errors=%d fresh %.3f/%.3f reuse %.3f/%.3f",errors,
                    allocations[0][60]/1e6,allocations[0][114]/1e6,
                    allocations[1][60]/1e6,allocations[1][114]/1e6));
            reuse.inBitmap.recycle();
            reuse.inBitmap=null;
        }
    }

    void accept(JpegSlice jpeg) {
        if (index>=360 || ++skip%3!=0) return;
        var header=JpegBands.inspect(jpeg);
        if (header==null || header.width()!=1024 || header.height()!=680 ||
                header.sampling()!=0x21 || header.interval()!=0) return;
        if (poolIndex<120) {
            bitmapPair(jpeg);
            return;
        }
        if (scratch==null) scratch=ByteBuffer.allocateDirect(6*1024*1024);
        if (!run(jpeg.data(),jpeg.offset(),jpeg.length(),scratch,index,t)) {
            Log.w("PlaneTrial","Unsupported frame "+index);
            index=360;
            scratch=null;
            return;
        }
        int i=index++;
        if (i<0) return;
        int row=i/2, start=(i%2)*2;
        bytes+=jpeg.length();
        for(int j=0;j<2;j++) {
            samples[start+j][row]=t[j];
            if(start==2) {
                samples[4+j][row]=t[2+j];
                samples[6+j][row]=t[j]+t[2+j];
            }
        }
        diffs+=t[4];
        max=Math.max(max,(int)t[5]);
        if(index%120==0) {
            int n=index/2;
            StringBuilder msg=new StringBuilder("n="+n+" bytes="+(bytes/index)+" different="+diffs+" max="+max);
            String[] names={"RGBA","422","halfRGBA","half422","pack","convert","totalRGBA","total422"};
            for(int k=0;k<8;k++) {
                long[] v=Arrays.copyOf(samples[k],n);
                Arrays.sort(v);
                msg.append(String.format(Locale.US," %s %.3f/%.3f",names[k],v[n/2]/1e6,v[n*95/100]/1e6));
            }
            Log.i("PlaneTrial",msg.toString());
        }
        if(index==360) scratch=null;
    }
}
