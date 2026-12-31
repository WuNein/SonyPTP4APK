package com.mya1.transfer.ui;

import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import com.mya1.transfer.ptp.SonyRemoteControl.JpegSlice;
import java.util.ArrayList;
import java.util.concurrent.*;

final class BandDecoder implements AutoCloseable {
    static { System.loadLibrary("mya1yolo"); }
    private static native boolean copyRows(Bitmap src, Bitmap dest, int y, int pos, int rows);
    private static native void pin(int core);
    private int next=1;
    private final ExecutorService pool=Executors.newFixedThreadPool(3,r -> {
        int core=next++;
        return new Thread(() -> {
            pin(core);
            r.run();
        },"MyA1-JPEG-"+core);
    });
    private final Bitmap[] reuse=new Bitmap[4];

    Bitmap read(JpegSlice jpeg, JpegBands.Header h, int sample) throws InterruptedException {
        int workers=sample==1 ? 4 : 3;
        var parts=JpegBands.split(jpeg,h,workers);
        if (parts==null) return null;
        Bitmap output=Bitmap.createBitmap(h.width()/sample,h.height()/sample,Bitmap.Config.ARGB_8888);
        output.setHasAlpha(false);
        var tasks=new ArrayList<Future<Boolean>>();
        for (int i=1;i<parts.length;i++) {
            int index=i;
            tasks.add(pool.submit(()->write(parts[index],sample,index,output)));
        }
        boolean success=write(parts[0],sample,0,output);
        // Join every submitted task before releasing or publishing the destination.
        for (var task:tasks) {
            try { success &= task.get(); }
            catch (ExecutionException error) { success=false; }
        }
        if (success) return output;
        output.recycle();
        return null;
    }

    // Every worker owns a distinct tile and a disjoint range of output scanlines.
    private boolean write(JpegBands.Part part,int sample,int index,Bitmap output) {
        var opts=new BitmapFactory.Options();
        opts.inSampleSize=sample;
        opts.inMutable=true;
        opts.inBitmap=reuse[index];
        Bitmap tile;
        try {
            tile=BitmapFactory.decodeByteArray(part.data(),0,part.data().length,opts);
        } catch (IllegalArgumentException mismatch) {
            return false;
        }
        reuse[index]=tile;
        return tile!=null && copyRows(tile,output,part.sourceY()/sample,part.destY()/sample,part.height()/sample);
    }

    public void close() { pool.shutdown(); }
}
