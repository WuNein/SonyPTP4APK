package com.mya1.transfer.ui;

import com.mya1.transfer.ptp.SonyRemoteControl.JpegSlice;

/** Only baseline, interleaved, three-component JPEG can take the band path. */
final class JpegBands {
    private static native boolean scan(byte[] data,int start,int end,int[] result);
    record Header(int width, int height, int sampling, int interval, int heightOffset, int scan) {
        // Offsets can vary with camera metadata even at a fixed image format.
        boolean sameFormat(Header other) {
            return other!=null && width==other.width && height==other.height &&
                    sampling==other.sampling && interval==other.interval;
        }
        int bandHeight() {
            int columns = (width + 8*(sampling>>4)-1)/(8*(sampling>>4));
            if (interval==0 || interval%columns!=0) return 0;
            return interval/columns*8*(sampling&15);
        }
    }

    private static int u16(byte[] d,int i) { return (d[i]&255)*256+(d[i+1]&255); }

    static Header inspect(JpegSlice jpeg) {
        byte[] d=jpeg.data();
        int p=jpeg.offset(), end=p+jpeg.length();
        if (p<0 || jpeg.length()<4 || p>d.length-jpeg.length() || u16(d,p)!=0xffd8) return null;
        p+=2;
        int width=0,height=0,sampling=0,interval=0,heightOffset=0;
        while (p<=end-4) {
            if ((d[p++]&255)!=255) return null;
            while (p<end && (d[p]&255)==255) p++;
            if (p>end-3) return null;
            int marker=d[p++]&255;
            int len=u16(d,p);
            if (len<2 || len>end-p) return null;
            if (marker==0xc0) {
                if (width!=0 || len!=17 || d[p+2]!=8 || d[p+7]!=3 ||
                        d[p+12]!=17 || d[p+15]!=17) return null;
                heightOffset=p+3;
                height=u16(d,heightOffset);
                width=u16(d,p+5);
                sampling=d[p+9]&255;
                if (width==0 || height==0 || (sampling!=0x22 && sampling!=0x21 && sampling!=0x11))
                    return null;
            } else if (marker==0xdd) {
                if (len!=4) return null;
                interval=u16(d,p+2);
            } else if (marker==0xda) {
                if (width==0 || len!=12 || d[p+2]!=3 || d[p+9]!=0 || d[p+10]!=63 || d[p+11]!=0)
                    return null;
                return new Header(width,height,sampling,interval,heightOffset,p+len);
            } else if (marker!=0xc4 && marker!=0xdb && marker!=0xfe && (marker<0xe0 || marker>0xef)) {
                return null;
            }
            p+=len;
        }
        return null;
    }

    record Part(byte[] data, int sourceY, int destY, int height) {}

    // Keep a neighboring interval at each seam for chroma interpolation.
    static Part[] split(JpegSlice jpeg, Header h, int workers) {
        int step=h.bandHeight();
        if (step==0 || workers<2 || workers>4 || h.height()>2160 || h.width()>3840 ||
                h.scan()-jpeg.offset()>16384 || jpeg.length()>2*1024*1024) return null;
        int rows=(h.height()+step-1)/step;
        if (rows<workers*3) return null;
        byte[] d=jpeg.data();
        int[] starts=new int[rows+1];
        if (!scan(d,h.scan(),jpeg.offset()+jpeg.length(),starts)) return null;
        int header=h.scan()-jpeg.offset();
        Part[] parts=new Part[workers];
        for (int i=0;i<workers;i++) {
            int first=i*rows/workers, last=(i+1)*rows/workers;
            int a=Math.max(0,first-1), b=Math.min(rows,last+1);
            byte[] out=new byte[header+starts[b]-starts[a]];
            System.arraycopy(d,jpeg.offset(),out,0,header);
            System.arraycopy(d,starts[a],out,header,out.length-header);
            int height=Math.min(b*step,h.height())-a*step;
            int k=h.heightOffset()-jpeg.offset();
            out[k]=(byte)(height>>8);
            out[k+1]=(byte)height;
            for (int j=a+1;j<b;j++) out[header+starts[j]-starts[a]-1]=(byte)(0xd0+(j-a-1)%8);
            out[out.length-1]=(byte)0xd9;
            parts[i]=new Part(out,(first-a)*step,first*step,Math.min(last*step,h.height())-first*step);
        }
        return parts;
    }
}
