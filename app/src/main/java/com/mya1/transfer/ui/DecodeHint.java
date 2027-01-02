package com.mya1.transfer.ui;

import android.content.Context;
import android.os.Build;
import android.os.PerformanceHintManager;
import android.os.Process;

/** Optional scheduling hint for the continuous live-view decoder only. */
final class DecodeHint implements AutoCloseable {
    private PerformanceHintManager.Session session;

    DecodeHint(Context context) {
        if (Build.VERSION.SDK_INT < 31) return;
        try {
            PerformanceHintManager manager = context.getSystemService(PerformanceHintManager.class);
            if (manager != null) session = manager.createHintSession(new int[]{Process.myTid()}, 4_000_000L);
        } catch (RuntimeException ignored) { }
    }

    void report(long duration) {
        if (Build.VERSION.SDK_INT >= 31 && session != null) {
            try { session.reportActualWorkDuration(duration); }
            catch (RuntimeException ignored) { close(); }
        }
    }

    @Override public void close() {
        if (Build.VERSION.SDK_INT >= 31 && session != null) {
            try { session.close(); }
            catch (RuntimeException ignored) { }
            session = null;
        }
    }
}
