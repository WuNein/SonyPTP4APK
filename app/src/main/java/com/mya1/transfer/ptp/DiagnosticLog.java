package com.mya1.transfer.ptp;

import android.util.Log;

import java.text.SimpleDateFormat;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Date;
import java.util.List;
import java.util.Locale;

/** Thread-safe ring-buffer logger for USB/PTP diagnostics and throughput tracking. */
public final class DiagnosticLog {
    private static final String TAG = "MyA1";
    private static final int MAX_ENTRIES = 200;

    public static final class Entry {
        public final long timestampMs;
        public final String level;
        public final String category;
        public final String message;

        Entry(long timestampMs, String level, String category, String message) {
            this.timestampMs = timestampMs;
            this.level = level;
            this.category = category;
            this.message = message;
        }

        public String format() {
            SimpleDateFormat fmt = new SimpleDateFormat("HH:mm:ss.SSS", Locale.US);
            return fmt.format(new Date(timestampMs))
                    + " [" + level + "/" + category + "] " + message;
        }
    }

    private final ArrayDeque<Entry> entries = new ArrayDeque<>(MAX_ENTRIES);

    public synchronized void info(String category, String message) {
        append("I", category, message);
        try {
            Log.i(TAG, "[" + category + "] " + message);
        } catch (RuntimeException ignored) {
            // Unit test environment without mocked android.util.Log
        }
    }

    public synchronized void warn(String category, String message) {
        append("W", category, message);
        try {
            Log.w(TAG, "[" + category + "] " + message);
        } catch (RuntimeException ignored) {
        }
    }

    public synchronized void error(String category, String message) {
        append("E", category, message);
        try {
            Log.e(TAG, "[" + category + "] " + message);
        } catch (RuntimeException ignored) {
        }
    }

    private void append(String level, String category, String message) {
        if (entries.size() >= MAX_ENTRIES) {
            entries.removeFirst();
        }
        entries.addLast(new Entry(System.currentTimeMillis(), level, category, message));
    }

    public synchronized List<Entry> snapshot() {
        return new ArrayList<>(entries);
    }

    public synchronized String formatAll() {
        StringBuilder sb = new StringBuilder();
        for (Entry entry : entries) {
            sb.append(entry.format()).append('\n');
        }
        return sb.toString();
    }
}
