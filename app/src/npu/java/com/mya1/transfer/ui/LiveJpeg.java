package com.mya1.transfer.ui;

import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import com.mya1.transfer.ptp.SonyRemoteControl.JpegSlice;
import java.util.function.Consumer;

/** Session-local decoder. Ordinary JPEGs never start helper threads. */
final class LiveJpeg implements AutoCloseable {
    private final Consumer<String> log;
    private JpegBands.Header format;
    private int sample;
    private BandDecoder bands;
    private JpegTrial trial;
    private boolean direct;
    private int warmup;
    private String name;

    LiveJpeg(Consumer<String> log) {
        this.log=log;
        try {
            if (NativeJpeg.preferPrime()) log.accept("JPEG CPU 6-7");
        } catch (LinkageError ignored) { }
    }

    Bitmap decode(JpegSlice jpeg, BitmapFactory.Options opts) throws InterruptedException {
        int size=opts.inSampleSize;
        var h=JpegBands.inspect(jpeg);
        if (sample!=size || (h==null ? format!=null : !h.sameFormat(format))) {
            close();
            sample=size;
            format=h;
            boolean eligible=h!=null && h.width()==1024 && h.height()==680 && (size==1 || size==2);
            if (eligible) {
                try {
                    if (h.interval()==0) direct=NativeJpeg.available();
                    else if (h.bandHeight()>0 && h.height()/h.bandHeight()>=12) bands=new BandDecoder();
                } catch (LinkageError error) {
                    log.accept("JPEG 加速库不可用");
                }
            }
            name=direct ? "原生单线程" : bands!=null ? "分块" : "常规";
            warmup=8;
            log.accept((h==null ? "JPEG 非常规帧头" :
                    "JPEG "+h.width()+"×"+h.height()+" 采样 0x"+Integer.toHexString(h.sampling())+
                    " DRI="+h.interval()+" MCU · 重启间隔行数 "+h.bandHeight())+
                    " · 1/"+size+" · "+name);
        }
        if (!direct && bands==null) return normal(jpeg,opts);
        if (warmup>0) {
            warmup--;
            return normal(jpeg,opts);
        }
        boolean validate=trial==null;
        boolean candidate=validate || trial.useCandidate();
        long start=System.nanoTime();
        Bitmap result;
        if (!candidate) result=normal(jpeg,opts);
        else if (direct) result=NativeJpeg.read(jpeg,size);
        else result=bands.read(jpeg,h,size);
        long cost=System.nanoTime()-start;
        if (result==null) {
            close();
            log.accept("JPEG 解码失败，恢复常规解码");
            return candidate ? normal(jpeg,opts) : null;
        }
        if (validate) {
            Bitmap reference=normal(jpeg,opts);
            if (reference!=null && result.sameAs(reference)) trial=new JpegTrial();
            else {
                log.accept("JPEG 像素校验失败，恢复常规解码");
                close();
            }
            result.recycle();
            return reference;
        }
        if (!trial.finished()) {
            trial.record(cost);
            if (trial.finished()) {
                log.accept(trial.summary(name));
                if (!trial.useCandidate()) close();
            }
        }
        return result;
    }

    private static Bitmap normal(JpegSlice jpeg,BitmapFactory.Options opts) {
        return BitmapFactory.decodeByteArray(jpeg.data(),jpeg.offset(),jpeg.length(),opts);
    }
    public void close() {
        if (bands!=null) bands.close();
        direct=false;
        bands=null;
        trial=null;
    }
}
