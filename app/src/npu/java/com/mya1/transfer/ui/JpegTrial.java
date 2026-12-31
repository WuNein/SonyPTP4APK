package com.mya1.transfer.ui;

import java.util.Arrays;

/** Compare four interleaved pairs of 30-frame blocks, excluding initial pixel validation. */
final class JpegTrial {
    private final long[] normal=new long[120], candidate=new long[120];
    private int count;
    private boolean chosen;
    boolean finished() { return count==240; }
    boolean useCandidate() {
        if (finished()) return chosen;
        int block=(count/30)%4;
        return block==1 || block==2;
    }
    void record(long ns) {
        if (finished()) return;
        boolean fast=useCandidate();
        int block=count/30;
        int offset=(block/4)*60+((block%4>=2) ? 30 : 0);
        (fast ? candidate : normal)[offset+count%30]=ns;
        if (++count==240) {
            Arrays.sort(normal);
            Arrays.sort(candidate);
            chosen=candidate[59]<normal[59]*.95 && candidate[113]<=normal[113];
        }
    }
    String summary(String name) {
        return String.format(java.util.Locale.US,
                "JPEG P50/P95 常规 %.2f/%.2f ms · %s %.2f/%.2f ms · 采用%s",
                normal[59]/1e6,normal[113]/1e6,name,candidate[59]/1e6,candidate[113]/1e6,
                chosen ? name : "常规");
    }
}
