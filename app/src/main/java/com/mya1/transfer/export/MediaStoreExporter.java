package com.mya1.transfer.export;

import android.content.ContentResolver;
import android.content.ContentValues;
import android.content.Context;
import android.content.SharedPreferences;
import android.net.Uri;
import android.os.Build;
import android.os.Environment;
import android.provider.MediaStore;

import com.mya1.transfer.ptp.CameraItem;
import com.mya1.transfer.ptp.DiagnosticLog;
import com.mya1.transfer.ptp.PtpTransport;

import java.io.IOException;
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
