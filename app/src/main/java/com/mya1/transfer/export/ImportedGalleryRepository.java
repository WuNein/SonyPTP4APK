package com.mya1.transfer.export;

import android.content.ContentResolver;
import android.content.ContentUris;
import android.content.Context;
import android.database.Cursor;
import android.net.Uri;
import android.os.Build;
import android.provider.MediaStore;

import com.mya1.transfer.ptp.CameraItem;
import com.mya1.transfer.ptp.CameraStorageParser;

import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Date;
import java.util.List;
import java.util.Locale;

/** Reads photos already exported into Pictures/MyA1 (and Download/MyA1 for RAW fallback). */
public final class ImportedGalleryRepository {

    public static final class LocalPhoto {
        public final Uri uri;
        public final String displayName;
        public final String mimeType;
        public final CameraItem.MediaKind kind;
        public final long sizeBytes;
        public final long dateMs;
        public final int width;
        public final int height;

        public LocalPhoto(
                Uri uri,
                String displayName,
                String mimeType,
                CameraItem.MediaKind kind,
                long sizeBytes,
                long dateMs,
                int width,
                int height) {
            this.uri = uri;
            this.displayName = displayName;
            this.mimeType = mimeType;
            this.kind = kind;
            this.sizeBytes = sizeBytes;
            this.dateMs = dateMs;
            this.width = width;
            this.height = height;
        }

        public String formattedDate() {
            if (dateMs <= 0) return "—";
            return new SimpleDateFormat("yyyy-MM-dd HH:mm", Locale.US).format(new Date(dateMs));
        }
    }

    private final Context appContext;

    public ImportedGalleryRepository(Context context) {
        this.appContext = context.getApplicationContext();
    }

    public List<LocalPhoto> loadImportedPhotos() {
        List<LocalPhoto> result = new ArrayList<>();
        queryCollection(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, result);
        queryCollection(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, result);
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            queryCollection(MediaStore.Downloads.EXTERNAL_CONTENT_URI, result);
        }
        result.sort((a, b) -> Long.compare(b.dateMs, a.dateMs));
        return result;
    }

    private void queryCollection(Uri collectionUri, List<LocalPhoto> out) {
        ContentResolver resolver = appContext.getContentResolver();
        List<String> cols = new ArrayList<>();
        cols.add(MediaStore.MediaColumns._ID);
        cols.add(MediaStore.MediaColumns.DISPLAY_NAME);
        cols.add(MediaStore.MediaColumns.MIME_TYPE);
        cols.add(MediaStore.MediaColumns.SIZE);
        cols.add(MediaStore.MediaColumns.DATE_ADDED);
        cols.add(MediaStore.MediaColumns.WIDTH);
        cols.add(MediaStore.MediaColumns.HEIGHT);
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            cols.add(MediaStore.MediaColumns.RELATIVE_PATH);
        }

        String selection = null;
        String[] selectionArgs = null;
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            selection = MediaStore.MediaColumns.RELATIVE_PATH + " LIKE ?";
            selectionArgs = new String[]{"%/" + MediaStoreExporter.ALBUM_SUBDIR + "/%"};
        }

        String sortOrder = MediaStore.MediaColumns.DATE_ADDED + " DESC";
        try (Cursor cursor = resolver.query(
                collectionUri,
                cols.toArray(new String[0]),
                selection,
                selectionArgs,
                sortOrder)) {
            if (cursor == null) return;
            int idIdx = cursor.getColumnIndexOrThrow(MediaStore.MediaColumns._ID);
            int nameIdx = cursor.getColumnIndexOrThrow(MediaStore.MediaColumns.DISPLAY_NAME);
            int mimeIdx = cursor.getColumnIndexOrThrow(MediaStore.MediaColumns.MIME_TYPE);
            int sizeIdx = cursor.getColumnIndexOrThrow(MediaStore.MediaColumns.SIZE);
            int dateIdx = cursor.getColumnIndexOrThrow(MediaStore.MediaColumns.DATE_ADDED);
            int widthIdx = cursor.getColumnIndex(MediaStore.MediaColumns.WIDTH);
            int heightIdx = cursor.getColumnIndex(MediaStore.MediaColumns.HEIGHT);

            while (cursor.moveToNext()) {
                long id = cursor.getLong(idIdx);
                String name = cursor.getString(nameIdx);
                if (name == null) continue;
                CameraItem.MediaKind kind = CameraStorageParser.classifyMediaKind(0, name);
                if (kind == null) continue;
                String mime = cursor.getString(mimeIdx);
                long size = cursor.getLong(sizeIdx);
                long dateSec = cursor.getLong(dateIdx);
                int width = widthIdx >= 0 ? cursor.getInt(widthIdx) : 0;
                int height = heightIdx >= 0 ? cursor.getInt(heightIdx) : 0;
                Uri itemUri = ContentUris.withAppendedId(collectionUri, id);
                out.add(new LocalPhoto(
                        itemUri,
                        name,
                        mime != null ? mime : kind.defaultMime,
                        kind,
                        size,
                        dateSec * 1000L,
                        width,
                        height));
            }
        } catch (SecurityException ignored) {
            // Permission not granted yet; UI shows empty prompt cleanly
        }
    }
}
