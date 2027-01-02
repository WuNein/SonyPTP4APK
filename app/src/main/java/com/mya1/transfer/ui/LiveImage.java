package com.mya1.transfer.ui;

import android.graphics.Bitmap;
import java.util.ArrayDeque;
import java.util.concurrent.atomic.AtomicInteger;

/** The display and the inference queue each own one reference. */
final class LiveImage {
    private final AtomicInteger readers = new AtomicInteger(2);
    private final Pool pool;
    final Bitmap image;
    final long receivedNs;

    LiveImage(Pool pool, Bitmap image, long receivedNs) {
        this.pool = pool;
        this.image = image;
        this.receivedNs = receivedNs;
    }

    // Only the UI thread, while it still owns the displayed reference.
    void retainForClick() { readers.incrementAndGet(); }

    void release() {
        if (readers.decrementAndGet() == 0) pool.put(image);
    }

    static final class Pool {
        private final ArrayDeque<Bitmap> free = new ArrayDeque<>();
        synchronized Bitmap take(int width, int height) {
            while (!free.isEmpty()) {
                Bitmap b = free.removeFirst();
                if (b.getWidth()==width && b.getHeight()==height) return b;
            }
            return null;
        }
        synchronized void put(Bitmap b) {
            if (free.size()<4 && b.isMutable() && !b.isRecycled()
                    && b.getConfig()==Bitmap.Config.ARGB_8888) free.addLast(b);
        }
    }
}
