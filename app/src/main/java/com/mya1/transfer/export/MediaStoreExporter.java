package com.mya1.transfer.export;

import android.app.ActivityManager;
import android.content.ContentResolver;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import android.content.ContentValues;
import android.content.Context;
import android.content.SharedPreferences;
import android.net.Uri;
import android.os.Build;
import android.os.Environment;
import android.os.ParcelFileDescriptor;
import android.provider.MediaStore;

import com.mya1.transfer.ptp.CameraItem;
import com.mya1.transfer.ptp.DiagnosticLog;
import com.mya1.transfer.ptp.PtpTransport;

import java.io.BufferedOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.HashSet;
import java.util.Set;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Bit-exact lossless exporter from Sony A1 USB PTP straight into Android MediaStore.
 *
 * - Never decodes or re-encodes through Bitmap: 10-bit HEIF (4:2:0 or 4:2:2) & ARW are preserved 100%.
 * - Renames Sony .HIF -> .heif with MIME_TYPE = "image/heif" in Pictures/MyA1.
 * - Uses IS_PENDING=1 on API 29+ and deletes incomplete rows automatically on cancel/error.
 */
public final class MediaStoreExporter {
    public static final String ALBUM_SUBDIR = "MyA1";
    private static final String PREFS_NAME = "mya1_exported_history";
    private static final String KEY_EXPORTED_SET = "exported_keys";

    private final Context appContext;
    private final PtpTransport transport;
    private final DiagnosticLog log;
    private final SharedPreferences prefs;
    private final Set<String> exportedKeys;

    public MediaStoreExporter(Context context, PtpTransport transport, DiagnosticLog log) {
        this.appContext = context.getApplicationContext();
        this.transport = transport;
        this.log = log;
        this.prefs = appContext.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE);
        this.exportedKeys = new HashSet<>(prefs.getStringSet(KEY_EXPORTED_SET, new HashSet<>()));
    }

    public synchronized boolean isAlreadyExported(CameraItem.Photo photo) {
        return exportedKeys.contains(photo.uniqueFileKey());
    }

    private synchronized void markExported(CameraItem.Photo photo) {
        exportedKeys.add(photo.uniqueFileKey());
        prefs.edit().putStringSet(KEY_EXPORTED_SET, new HashSet<>(exportedKeys)).apply();
    }

    public Uri exportPhotoLossless(
            CameraItem.Photo photo,
            PtpTransport.TransferProgress progress,
            AtomicBoolean cancelled) throws Exception {
        ContentResolver resolver = appContext.getContentResolver();
        String outputName = photo.exportFilename();
        String mimeType = photo.exportMimeType();

        Uri targetUri = insertMediaStoreRow(resolver, photo, outputName, mimeType);
        if (targetUri == null) {
            throw new IOException("无法在系统相册中创建文件：" + outputName);
        }

        boolean completed = false;
        try {
            try (OutputStream rawOut = resolver.openOutputStream(targetUri, "w")) {
                if (rawOut == null) {
                    throw new IOException("无法打开 MediaStore 输出流：" + outputName);
                }
                java.io.BufferedOutputStream out = new java.io.BufferedOutputStream(rawOut, 512 * 1024);
                transport.streamPhotoTo(
                        photo,
                        out,
                        progress,
                        cancelled);
                out.flush();
            }

            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                ContentValues publish = new ContentValues();
                publish.put(MediaStore.MediaColumns.IS_PENDING, 0);
                resolver.update(targetUri, publish, null, null);
            }
            completed = true;
            markExported(photo);
            log.info("export", "无损导出完成：" + photo.filename + " -> " + outputName
                    + " (" + mimeType + ", " + CameraItem.formatBytes(photo.sizeBytes) + ")");
            return targetUri;
        } finally {
            if (!completed) {
                try {
                    resolver.delete(targetUri, null, null);
                } catch (RuntimeException ignored) {
                }
            }
        }
    }

    public static final class HeicExportResult {
        public final Uri uri;
        public final String displayName;
        public final Heic10BitTranscoder.TranscodeResult transcode;

        public HeicExportResult(Uri uri, String displayName, Heic10BitTranscoder.TranscodeResult transcode) {
            this.uri = uri;
            this.displayName = displayName;
            this.transcode = transcode;
        }
    }

    /**
     * Converts a local MediaStore Sony .heif/.heic URI into a standard 512x512 tiled 10-bit HEIC
     * that OEM galleries (ColorOS/OxygenOS) can pinch-zoom at full 50MP resolution.
     */
    public HeicExportResult exportLocalUriAsGallery10BitHeic(
            Uri sourceUri,
            String displayName,
            Heic10BitTranscoder.ProgressCallback progress,
            AtomicBoolean cancelled) throws Exception {
        File tmp = File.createTempFile("mya1_src_", ".heif", appContext.getCacheDir());
        try {
            try (InputStream in = appContext.getContentResolver().openInputStream(sourceUri);
                 OutputStream out = new BufferedOutputStream(new FileOutputStream(tmp), 256 * 1024)) {
                if (in == null) throw new IOException("无法读取本地文件");
                byte[] buf = new byte[64 * 1024];
                int n;
                while ((n = in.read(buf)) > 0) {
                    out.write(buf, 0, n);
                }
            }
            try (Heic10BitTranscoder.Prepared frame = Heic10BitTranscoder.prepare(tmp, progress)) {
                return exportFileAsGallery10BitHeic(frame, stripExtension(displayName), 0L, progress, cancelled);
            }
        } finally {
            //noinspection ResultOfMethodCallIgnored
            tmp.delete();
        }
    }

    /**
     * Exports a Sony A1 camera .HIF directly as a 512x512 tiled 10-bit HEIC for system gallery zoom.
     * Reuses cachedFullFile when already fetched to avoid reading USB twice!
     */
    public HeicExportResult exportCameraPhotoAsGallery10BitHeic(
            CameraItem.Photo photo,
            File cachedFileIfReady,
            PtpTransport.TransferProgress dlProgress,
            Heic10BitTranscoder.ProgressCallback encProgress,
            AtomicBoolean cancelled) throws Exception {
        try (HeicBatch batch = new HeicBatch(cancelled)) {
            return batch.export(photo, cachedFileIfReady, null, null, dlProgress, encProgress);
        }
    }

    /** One decoded frame ahead. Only the foreground frame can create a MediaStore row. */
    public final class HeicBatch implements AutoCloseable {
        private final AtomicBoolean cancelled;
        private final ExecutorService reader = Executors.newSingleThreadExecutor();
        private Future<Heic10BitTranscoder.Prepared> pending;
        private String pendingKey;

        public HeicBatch(AtomicBoolean cancelled) {
            this.cancelled = cancelled;
        }

        public HeicExportResult export(CameraItem.Photo photo, File cached, CameraItem.Photo next,
                                       File nextCached, PtpTransport.TransferProgress download,
                                       Heic10BitTranscoder.ProgressCallback progress) throws Exception {
            if (pending != null && !photo.uniqueFileKey().equals(pendingKey)) {
                throw new IllegalStateException("预读照片与导入队列不匹配");
            }
            if (pending != null && !pending.isDone() && progress != null) progress.onProgress(0, 0);
            try (Heic10BitTranscoder.Prepared frame = pending == null
                    ? prepareCamera(photo, cached, download, progress, cancelled) : takePending()) {
                if (cancelled.get()) throw new PtpTransport.CancelledException();
                if (next != null && canPrefetch(frame)) {
                    pendingKey = next.uniqueFileKey();
                    pending = reader.submit(() -> prepareCamera(next, nextCached, null, null, cancelled));
                }
                HeicExportResult result = exportFileAsGallery10BitHeic(frame, stripExtension(photo.filename),
                        photo.capturedAtEpochMs, progress, cancelled);
                markExported(photo);
                return result;
            }
        }

        private boolean canPrefetch(Heic10BitTranscoder.Prepared frame) {
            ActivityManager manager = appContext.getSystemService(ActivityManager.class);
            if (manager == null || manager.isLowRamDevice()) return false;
            ActivityManager.MemoryInfo memory = new ActivityManager.MemoryInfo();
            manager.getMemoryInfo(memory);
            long reserve = Math.max(768L << 20, 3L * (frame.grid != null ? frame.grid.capacity() : frame.bitmap.getAllocationByteCount()));
            return !memory.lowMemory && memory.availMem > memory.threshold + reserve;
        }

        private Heic10BitTranscoder.Prepared takePending() throws Exception {
            boolean interrupted = false;
            try {
                while (true) {
                    try {
                        return pending.get();
                    } catch (InterruptedException e) {
                        interrupted = true;
                        cancelled.set(true);
                    } catch (ExecutionException e) {
                        if (e.getCause() instanceof Exception) throw (Exception) e.getCause();
                        throw e;
                    }
                }
            } finally {
                pending = null;
                pendingKey = null;
                if (interrupted) Thread.currentThread().interrupt();
            }
        }

        @Override public void close() {
            reader.shutdown();
            if (pending != null) {
                cancelled.set(true);
                try {
                    takePending().close();
                } catch (Exception ignored) {
                    // A cancelled read never produced a bitmap.
                }
            }
        }
    }

    private Heic10BitTranscoder.Prepared prepareCamera(CameraItem.Photo photo, File cachedFileIfReady,
            PtpTransport.TransferProgress dlProgress, Heic10BitTranscoder.ProgressCallback encProgress,
            AtomicBoolean cancelled) throws Exception {
        if (cancelled.get()) throw new PtpTransport.CancelledException();
        File sourceFile = cachedFileIfReady;
        File tempDownload = null;
        try {
            if (sourceFile == null || !sourceFile.exists() || sourceFile.length() <= 0) {
                tempDownload = File.createTempFile("mya1_usb_", ".hif", appContext.getCacheDir());
                try (OutputStream out = new BufferedOutputStream(new FileOutputStream(tempDownload), 512 * 1024)) {
                    transport.streamPhotoTo(photo, out, dlProgress, cancelled);
                }
                sourceFile = tempDownload;
            }
            if (cancelled.get()) throw new PtpTransport.CancelledException();
            return Heic10BitTranscoder.prepare(sourceFile, encProgress);
        } finally {
            if (tempDownload != null) {
                //noinspection ResultOfMethodCallIgnored
                tempDownload.delete();
            }
        }
    }

    private HeicExportResult exportFileAsGallery10BitHeic(
            Heic10BitTranscoder.Prepared sourceHeif,
            String baseName,
            long capturedAtMs,
            Heic10BitTranscoder.ProgressCallback progress,
            AtomicBoolean cancelled) throws Exception {
        ContentResolver resolver = appContext.getContentResolver();
        String outputName = baseName + "_10bit.heic";
        ContentValues values = new ContentValues();
        values.put(MediaStore.MediaColumns.DISPLAY_NAME, outputName);
        values.put(MediaStore.MediaColumns.MIME_TYPE, "image/heic");
        if (capturedAtMs > 0) {
            values.put(MediaStore.Images.Media.DATE_TAKEN, capturedAtMs);
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            values.put(MediaStore.MediaColumns.RELATIVE_PATH,
                    Environment.DIRECTORY_PICTURES + "/" + ALBUM_SUBDIR);
            values.put(MediaStore.MediaColumns.IS_PENDING, 1);
        }

        Uri targetUri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values);
        if (targetUri == null) {
            throw new IOException("无法在系统相册中创建文件：" + outputName);
        }

        boolean completed = false;
        try {
            Heic10BitTranscoder.TranscodeResult res;
            try (ParcelFileDescriptor pfd = resolver.openFileDescriptor(targetUri, "rw")) {
                if (pfd == null) {
                    throw new IOException("无法打开输出文件描述符：" + outputName);
                }
                res = Heic10BitTranscoder.encode(
                        sourceHeif, pfd.getFileDescriptor(), log, progress, cancelled);
                if (cancelled.get()) throw new PtpTransport.CancelledException();
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                ContentValues publish = new ContentValues();
                publish.put(MediaStore.MediaColumns.IS_PENDING, 0);
                resolver.update(targetUri, publish, null, null);
            }
            completed = true;
            log.info("export", "相册高清 HEIC 导出完成：" + outputName
                    + " (" + (res.is10Bit ? "10-bit" : "8-bit") + " 512分块)");
            return new HeicExportResult(targetUri, outputName, res);
        } finally {
            if (!completed) {
                try {
                    resolver.delete(targetUri, null, null);
                } catch (RuntimeException ignored) {
                }
            }
        }
    }

    private static String stripExtension(String name) {
        if (name == null || name.isEmpty()) return "IMG";
        int dot = name.lastIndexOf('.');
        String base = dot > 0 ? name.substring(0, dot) : name;
        return base.endsWith("_10bit") ? base.substring(0, base.length() - 6) : base;
    }

    private Uri insertMediaStoreRow(
            ContentResolver resolver,
            CameraItem.Photo photo,
            String outputName,
            String mimeType) {
        ContentValues values = new ContentValues();
        values.put(MediaStore.MediaColumns.DISPLAY_NAME, outputName);
        values.put(MediaStore.MediaColumns.MIME_TYPE, mimeType);
        if (photo.kind == CameraItem.MediaKind.VIDEO) {
            if (photo.capturedAtEpochMs > 0) {
                values.put(MediaStore.Video.Media.DATE_TAKEN, photo.capturedAtEpochMs);
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                values.put(MediaStore.MediaColumns.RELATIVE_PATH,
                        Environment.DIRECTORY_MOVIES + "/" + ALBUM_SUBDIR);
                values.put(MediaStore.MediaColumns.IS_PENDING, 1);
            }
            return resolver.insert(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, values);
        }

        if (photo.capturedAtEpochMs > 0) {
            values.put(MediaStore.Images.Media.DATE_TAKEN, photo.capturedAtEpochMs);
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            values.put(MediaStore.MediaColumns.RELATIVE_PATH,
                    Environment.DIRECTORY_PICTURES + "/" + ALBUM_SUBDIR);
            values.put(MediaStore.MediaColumns.IS_PENDING, 1);
        }

        try {
            Uri uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values);
            if (uri != null) return uri;
        } catch (IllegalArgumentException rawRejected) {
            // Some OEM Android builds reject image/x-sony-arw in MediaStore.Images; fall back to Downloads
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                log.warn("export", "MediaStore.Images 拒绝 " + mimeType + "，回退写入 Download/MyA1");
                ContentValues dlValues = new ContentValues();
                dlValues.put(MediaStore.MediaColumns.DISPLAY_NAME, outputName);
                dlValues.put(MediaStore.MediaColumns.MIME_TYPE, "application/octet-stream");
                dlValues.put(MediaStore.MediaColumns.RELATIVE_PATH,
                        Environment.DIRECTORY_DOWNLOADS + "/" + ALBUM_SUBDIR);
                dlValues.put(MediaStore.MediaColumns.IS_PENDING, 1);
                return resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, dlValues);
            }
            throw rawRejected;
        }
        return null;
    }
}
