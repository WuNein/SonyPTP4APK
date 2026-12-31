package com.mya1.transfer.ui;

import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import com.mya1.transfer.ptp.SonyRemoteControl.JpegSlice;
import java.util.function.Consumer;

final class LiveJpeg implements AutoCloseable {
    LiveJpeg(Consumer<String> log) {}
    Bitmap decode(JpegSlice jpeg, BitmapFactory.Options opts) {
        return BitmapFactory.decodeByteArray(jpeg.data(),jpeg.offset(),jpeg.length(),opts);
    }
    public void close() {}
}
