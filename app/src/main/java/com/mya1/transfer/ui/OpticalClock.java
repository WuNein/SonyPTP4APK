package com.mya1.transfer.ui;

import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.view.View;
import android.view.ViewGroup;
import android.app.Activity;
import java.util.concurrent.atomic.AtomicLongArray;
import java.io.BufferedWriter;
import java.io.FileWriter;
import java.io.IOException;

/** Lab-only optical loop. All timestamps use the same monotonic device clock. */
final class OpticalClock extends View {
    private final AtomicLongArray draws = new AtomicLongArray(4096);
    private final Paint paint = new Paint();
    private volatile int serial;
    private volatile String status = "Align screen horizontally inside camera frame";
    private int[] top = new int[0], bottom = new int[0], diff = new int[0];
    private int total, good;
    private BufferedWriter log;

    OpticalClock(Activity host) {
        super(host);
        host.addContentView(this, new ViewGroup.LayoutParams(-1, -1));
        setClickable(true);
        try {
            log = new BufferedWriter(new FileWriter(new java.io.File(host.getFilesDir(),
                    "optical-" + System.currentTimeMillis() + ".csv")));
            log.write("index,requested,received,decoded,upper,lower,upperDraw,lowerDraw,serial,scanEnd\n");
        } catch (IOException e) { android.util.Log.e("Optical","open",e); }
    }

    @Override protected void onDraw(Canvas canvas) {
        int n = ++serial & 4095;
        draws.set(n, System.nanoTime());
        int bits = (2 << 14) | ((n ^ (n >>> 1)) << 2) | 1;
        float w = getWidth(), h = getHeight(), cell = w * .05f;
        canvas.drawRect(0,h*.29f,w,h*.71f,paintColor(Color.BLACK));
        for (int i=0; i<16; i++) {
            float x = w*.1f + i*cell;
            boolean one = (bits & (0x8000 >>> i)) != 0;
            canvas.drawRect(x, h*(one ? .32f : .5f), x+cell, h*(one ? .5f : .68f),
                    paintColor(Color.WHITE));
        }
        paint.setTextSize(w*.012f);
        canvas.drawText(status,w*.1f,h*.707f,paintColor(Color.WHITE));
        postInvalidateOnAnimation();
    }

    private Paint paintColor(int c) { paint.setColor(c); return paint; }

    // Locate complementary guard cells at both ends. Decode each row independently.
    private int scan(Bitmap bitmap, long received) {
        int w = bitmap.getWidth(), h = bitmap.getHeight();
        if (top.length != w) {
            top = new int[w]; bottom = new int[w]; diff = new int[w];
        }
        for (int j=0; j<=28; j++) {
            int y = h/2 + ((j%2==0 ? j : -j)+1)*h/100;
            int d = h/20;
            bitmap.getPixels(top,0,w,0,y-d,w,1);
            bitmap.getPixels(bottom,0,w,0,y+d,w,1);
            for (int x=0;x<w;x++) {
                top[x] = (top[x] >> 8) & 255;
                bottom[x] = (bottom[x] >> 8) & 255;
                diff[x] = top[x]-bottom[x];
            }
            for (int l=1; l<w*32/100; l++) {
                if (diff[l]<30 || diff[l-1]>=30) continue;
                for (int r=w-2; r>w*68/100; r--) {
                    if (diff[r]<30 || diff[r+1]>=30) continue;
                    double step=(r-l+1)/16.0;
                    if (diff[l+(int)(step*1.5)]>-30 || diff[r-(int)(step*1.5)]>-30) continue;
                    int a=read(top,l,step,false), b=read(bottom,l,step,true);
                    if (a<0 || b<0 || Math.min((a-b)&4095,(b-a)&4095)>1) continue;
                    long age=received-draws.get(a), age2=received-draws.get(b);
                    if (age>0 && age<1000000000L && age2>0 && age2<1000000000L)
                        return (a<<12)|b;
                }
            }
        }
        return -1;
    }

    private int read(int[] row,int left,double step,boolean invert) {
        int white=(row[left+(int)(.5*step)]+row[left+(int)(15.5*step)])/2;
        int black=(row[left+(int)(1.5*step)]+row[left+(int)(14.5*step)])/2;
        if ((invert ? black-white : white-black)<30) return -1;
        int bits=0;
        for(int i=2;i<14;i++) {
            int x=left+(int)((i+.5)*step);
            int value=(row[x-2]+row[x]+row[x+2])/3;
            int delta=2*value-white-black;
            if(Math.abs(delta)<Math.abs(white-black)/4) return -1;
            bits=(bits<<1)|((delta>0)^invert ? 1:0);
        }
        bits ^= bits>>>1; bits ^= bits>>>2; bits ^= bits>>>4; bits ^= bits>>>8;
        return bits;
    }

    synchronized void sample(Bitmap bitmap,long requested,long received,long decoded) {
        int code=scan(bitmap,received);
        int a=code>>12,b=code<0 ? -1 : code&4095;
        long t=a<0 ? 0 : draws.get(a), u=b<0 ? 0 : draws.get(b);
        total++;
        if(code>=0) good++;
        if(total%10==0) status="Read "+good+" / "+total+(code>=0 ?
                "    Screen to JPEG "+((received-t)/1000000)+" ms" : "    Align camera");
        if(log==null) return;
        try {
            log.write(total+","+requested+","+received+","+decoded+","+a+","+b+","+t+","+u+","+serial+","+System.nanoTime()+"\n");
            if(total%30==0) log.flush();
            if(total%150==0) android.util.Log.i("Optical",status);
        } catch(IOException e) { android.util.Log.e("Optical","write",e); close(); }
    }

    synchronized void close() {
        if(log!=null) try { log.close(); } catch(IOException ignored) {}
        log=null;
    }
}

