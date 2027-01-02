package com.mya1.transfer.ui;

import android.graphics.Bitmap;
import com.mya1.transfer.ptp.SonyRemoteControl.JpegSlice;

final class NativeJpeg {
    static { System.loadLibrary("mya1yolo"); }
    static native boolean available();
    static native boolean preferPrime();
    private static native boolean decode(byte[] data,int offset,int length,Bitmap out,int sample);

    static Bitmap read(JpegSlice jpeg,int sample) {
        Bitmap out=Bitmap.createBitmap(1024/sample,680/sample,Bitmap.Config.ARGB_8888);
        out.setHasAlpha(false);
        if (decode(jpeg.data(),jpeg.offset(),jpeg.length(),out,sample)) return out;
        out.recycle();
        return null;
    }
}
