package com.mya1.transfer.ptp;

import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/** Domain models for Sony A1 PTP/RemoteTransfer storage volumes, photo items, and RAW+HEIF pairs. */
public final class CameraItem {

    public enum MediaKind {
        HEIF("HIF", "image/heif"),
        RAW("ARW", "image/x-sony-arw"),
        JPEG("JPG", "image/jpeg"),
        VIDEO("MP4", "video/mp4");

        public final String shortLabel;
        public final String defaultMime;

        MediaKind(String shortLabel, String defaultMime) {
            this.shortLabel = shortLabel;
            this.defaultMime = defaultMime;
        }
    }

    public static final class Volume {
        public final long id;
        public final String name;
        public final long capacityBytes;
        public final long freeBytes;
        public final long freeImages;
        public final boolean readOnly;

        public Volume(
                long id,
                String name,
                long capacityBytes,
                long freeBytes,
                long freeImages,
                boolean readOnly) {
            this.id = id;
            this.name = name;
            this.capacityBytes = capacityBytes;
            this.freeBytes = freeBytes;
            this.freeImages = freeImages;
            this.readOnly = readOnly;
        }
    }

    public static final class Photo {
        public final long handle;
        public final long storageId;
        public final int formatCode;
        public final String filename;
        public final String baseStem;
        public final MediaKind kind;
        public final long sizeBytes;
        public final int width;
        public final int height;
        public final String capturedAtDisplay;
        public final long capturedAtEpochMs;
        public final boolean protectedObject;

        // Sony PC RemoteTransfer (0x923B-0x923E) coordinates
        public final boolean isRemoteTransfer;
        public final int remoteSlot;
        public final long remoteContentId;
        public final int remoteFileId;

        public Photo(
                long handle,
                long storageId,
                int formatCode,
                String filename,
                MediaKind kind,
                long sizeBytes,
                int width,
                int height,
                String capturedAtDisplay,
                long capturedAtEpochMs,
                boolean protectedObject) {
            this(handle, storageId, formatCode, filename, kind, sizeBytes,
                    width, height, capturedAtDisplay, capturedAtEpochMs,
                    protectedObject, false, 0, 0L, 0);
        }

        public Photo(
                long handle,
                long storageId,
                int formatCode,
                String filename,
                MediaKind kind,
                long sizeBytes,
                int width,
                int height,
                String capturedAtDisplay,
                long capturedAtEpochMs,
                boolean protectedObject,
                boolean isRemoteTransfer,
                int remoteSlot,
                long remoteContentId,
                int remoteFileId) {
            this.handle = handle;
            this.storageId = storageId;
            this.formatCode = formatCode;
            this.filename = filename;
            this.baseStem = extractBaseStem(filename);
            this.kind = kind;
            this.sizeBytes = sizeBytes;
            this.width = width;
            this.height = height;
            this.capturedAtDisplay = capturedAtDisplay;
            this.capturedAtEpochMs = capturedAtEpochMs;
            this.protectedObject = protectedObject;
            this.isRemoteTransfer = isRemoteTransfer;
            this.remoteSlot = remoteSlot;
            this.remoteContentId = remoteContentId;
            this.remoteFileId = remoteFileId;
        }

        /** Combined parameter for Sony 0x923D / 0x923E: (slot << 24) | fileId. */
        public long remoteFileParam() {
            return (((long) remoteSlot & 0xFFL) << 24) | (remoteFileId & 0xFFFFL);
        }

        /** Shared key across RAW+HEIF / RAW+JPG pairs on the same card for thumbnail dedup. */
        public String sharedThumbKey(String deviceId) {
            return deviceId + "_" + Long.toHexString(storageId) + "_" + baseStem;
        }

        /** Unique key for export tracking and full-res preview cache. */
        public String uniqueFileKey() {
            return Long.toHexString(storageId) + "_" + filename + "_" + sizeBytes + "_" + capturedAtDisplay;
        }

        /**
         * Output filename when exporting losslessly to Android MediaStore.
         * Sony .HIF files are renamed to .heif so Android Gallery / Photos recognizes them cleanly.
         */
        public String exportFilename() {
            if (kind == MediaKind.HEIF) {
                String lower = filename.toLowerCase(Locale.ROOT);
                if (lower.endsWith(".hif")) {
                    return filename.substring(0, filename.length() - 4) + ".heif";
                }
                if (!lower.endsWith(".heif") && !lower.endsWith(".heic")) {
                    return filename + ".heif";
                }
            }
            return filename;
        }

        public String exportMimeType() {
            if (kind == MediaKind.HEIF) return "image/heif";
            if (kind == MediaKind.JPEG) return "image/jpeg";
            if (kind == MediaKind.VIDEO) {
                String lower = filename.toLowerCase(Locale.ROOT);
                if (lower.endsWith(".mov")) return "video/quicktime";
                return "video/mp4";
            }
            String lower = filename.toLowerCase(Locale.ROOT);
            if (lower.endsWith(".dng")) return "image/x-adobe-dng";
            if (lower.endsWith(".nef")) return "image/x-nikon-nef";
            if (lower.endsWith(".cr3") || lower.endsWith(".cr2")) return "image/x-canon-cr2";
            return "image/x-sony-arw";
        }
    }

    /**
     * A display card in the gallery grid.
     * In grouped mode, a Sony A1 RAW+HEIF pair (e.g. DSC01234.HIF + DSC01234.ARW)
     * collapses into one card that prefers the HEIF/JPEG source for thumbnails and viewing.
     */
    public static final class GalleryEntry {
        public final Photo primary;
        public final Photo companionRaw;

        public GalleryEntry(Photo primary, Photo companionRaw) {
            this.primary = primary;
            this.companionRaw = companionRaw;
        }

        public boolean isPaired() {
            return companionRaw != null;
        }

        public long thumbHandle() {
            return primary.handle;
        }

        public String badgeText() {
            if (companionRaw != null) {
                return primary.kind.shortLabel + "+RAW";
            }
            return primary.kind.shortLabel;
        }

        public long totalSizeBytes() {
            return primary.sizeBytes + (companionRaw != null ? companionRaw.sizeBytes : 0L);
        }

        public List<Photo> allPhotos() {
            if (companionRaw == null) {
                return Collections.singletonList(primary);
            }
            List<Photo> list = new ArrayList<>(2);
            list.add(primary);
            list.add(companionRaw);
            return list;
        }
    }

    public static final class Snapshot {
        public final String deviceId;
        public final String cameraName;
        public final List<Volume> volumes;
        public final List<Photo> photos;
        /** Maps sharedThumbKey -> preferred Photo (HEIF/JPG over RAW) for shared thumbnail dedup. */
        public final Map<String, Photo> preferredThumbPhotos;

        public Snapshot(
                String deviceId,
                String cameraName,
                List<Volume> volumes,
                List<Photo> photos) {
            this.deviceId = deviceId;
            this.cameraName = cameraName;
            this.volumes = Collections.unmodifiableList(new ArrayList<>(volumes));
            this.photos = Collections.unmodifiableList(new ArrayList<>(photos));
            this.preferredThumbPhotos = Collections.unmodifiableMap(
                    buildPreferredThumbPhotos(deviceId, photos));
        }

        public Photo preferredThumbPhotoFor(Photo photo) {
            Photo preferred = preferredThumbPhotos.get(photo.sharedThumbKey(deviceId));
            return preferred != null ? preferred : photo;
        }

        public long preferredThumbHandleFor(Photo photo) {
            return preferredThumbPhotoFor(photo).handle;
        }

        public long totalCapacityBytes() {
            long sum = 0;
            for (Volume v : volumes) {
                if (v.capacityBytes > 0) sum += v.capacityBytes;
            }
            return sum;
        }

        public long totalFreeBytes() {
            long sum = 0;
            for (Volume v : volumes) {
                if (v.freeBytes > 0) sum += v.freeBytes;
            }
            return sum;
        }

        public int countByKind(MediaKind kind) {
            int count = 0;
            for (Photo p : photos) {
                if (p.kind == kind) count++;
            }
            return count;
        }
    }

    private static Map<String, Photo> buildPreferredThumbPhotos(
            String deviceId,
            List<Photo> photos) {
        Map<String, Photo> best = new LinkedHashMap<>();
        for (Photo photo : photos) {
            String key = photo.sharedThumbKey(deviceId);
            Photo existing = best.get(key);
            if (existing == null || thumbPriority(photo.kind) > thumbPriority(existing.kind)) {
                best.put(key, photo);
            }
        }
        return best;
    }

    private static int thumbPriority(MediaKind kind) {
        if (kind == MediaKind.HEIF) return 3;
        if (kind == MediaKind.JPEG) return 2;
        return 1; // RAW
    }

    public static List<GalleryEntry> buildEntries(
            List<Photo> photos,
            MediaKind filterKind,
            boolean groupPairs) {
        if (!groupPairs || filterKind != null) {
            List<GalleryEntry> flat = new ArrayList<>();
            for (Photo photo : photos) {
                if (filterKind == null || photo.kind == filterKind) {
                    flat.add(new GalleryEntry(photo, null));
                }
            }
            return flat;
        }
        Map<String, List<Photo>> byStem = new LinkedHashMap<>();
        for (Photo photo : photos) {
            String key = photo.storageId + ":" + photo.baseStem;
            byStem.computeIfAbsent(key, k -> new ArrayList<>(2)).add(photo);
        }
        List<GalleryEntry> grouped = new ArrayList<>(byStem.size());
        for (List<Photo> bucket : byStem.values()) {
            if (bucket.size() == 1) {
                grouped.add(new GalleryEntry(bucket.get(0), null));
                continue;
            }
            Photo nonRaw = null;
            Photo raw = null;
            for (Photo p : bucket) {
                if (p.kind == MediaKind.RAW) {
                    if (raw == null) raw = p;
                } else {
                    if (nonRaw == null || thumbPriority(p.kind) > thumbPriority(nonRaw.kind)) {
                        nonRaw = p;
                    }
                }
            }
            if (nonRaw != null && raw != null) {
                grouped.add(new GalleryEntry(nonRaw, raw));
                for (Photo extra : bucket) {
                    if (extra != nonRaw && extra != raw) {
                        grouped.add(new GalleryEntry(extra, null));
                    }
                }
            } else {
                for (Photo p : bucket) {
                    grouped.add(new GalleryEntry(p, null));
                }
            }
        }
        return grouped;
    }

    public static String extractBaseStem(String filename) {
        if (filename == null) return "";
        int dot = filename.lastIndexOf('.');
        String stem = dot > 0 ? filename.substring(0, dot) : filename;
        return stem.toUpperCase(Locale.ROOT);
    }

    public static String formatBytes(long bytes) {
        if (bytes < 1024L) return bytes + " B";
        double kb = bytes / 1024.0;
        if (kb < 1024.0) return String.format(Locale.US, "%.1f KB", kb);
        double mb = kb / 1024.0;
        if (mb < 1024.0) return String.format(Locale.US, "%.1f MB", mb);
        double gb = mb / 1024.0;
        return String.format(Locale.US, "%.2f GB", gb);
    }

    private CameraItem() {}
}
