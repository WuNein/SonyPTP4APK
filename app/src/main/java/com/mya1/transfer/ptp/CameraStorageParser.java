package com.mya1.transfer.ptp;

import java.nio.charset.StandardCharsets;
import java.text.ParseException;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Date;
import java.util.List;
import java.util.Locale;
import java.util.TimeZone;

/**
 * Standard ISO 15740 (PTP/MTP) dataset parser with explicit Sony A1 .HIF / 10-bit HEIF support.
 *
 * Adapted from ZENCHE's MIT-licensed CameraStorage.java and enhanced to:
 * - Match Sony .HIF / .HEIF / .HEIC both by PTP ObjectFormatCode (0x3812) AND by filename
 *   extension (because Sony firmware frequently reports 0x3800 Undefined or vendor codes for .HIF).
 * - Filter out hidden files (._*) and camera database/sidecar files (.XML, .THM, .BIN, .MDB).
 */
public final class CameraStorageParser {
    public static final int FORMAT_UNDEFINED = 0x3800;
    public static final int FORMAT_EXIF_JPEG = 0x3801;
    public static final int FORMAT_HEIF = 0x3812;
    public static final int FORMAT_SONY_ARW = 0xB101;
    public static final int FORMAT_MP4 = 0xB982;
    public static final int FORMAT_MPEG = 0x300B;
    public static final int FORMAT_ASF = 0x300C;

    public static List<Long> parseU32Array(byte[] data) {
        if (data == null || data.length < 4) return Collections.emptyList();
        int count = safeCount(u32(data, 0), data.length - 4, 4);
        List<Long> result = new ArrayList<>(count);
        for (int i = 0; i < count; i++) {
            result.add(u32(data, 4 + i * 4));
        }
        return result;
    }

    public static CameraItem.Volume parseStorageInfo(long storageId, byte[] data) {
        if (data == null || data.length < 26) {
            return new CameraItem.Volume(storageId, storageLabel(storageId), 0, 0, 0, false);
        }
        int accessCapability = u16(data, 4);
        long capacity = u64Saturated(data, 6);
        long free = u64Saturated(data, 14);
        long freeImages = u32(data, 22);
        PtpString description = ptpString(data, 26);
        PtpString label = ptpString(data, description.nextOffset);
        String name = !label.value.isEmpty()
                ? label.value
                : !description.value.isEmpty() ? description.value : storageLabel(storageId);
        return new CameraItem.Volume(
                storageId,
                name,
                capacity,
                free,
                freeImages,
                accessCapability != 0);
    }

    public static boolean isAssociation(byte[] data) {
        return data != null && data.length >= 52 && u16(data, 42) != 0;
    }

    public static CameraItem.Photo parseObjectInfo(long handle, byte[] data) {
        if (data == null || data.length < 52) return null;
        long storageId = u32(data, 0);
        int formatCode = u16(data, 4);
        boolean protectedObject = u16(data, 6) != 0;
        long size = u32(data, 8);
        int width = saturatedInt(u32(data, 26));
        int height = saturatedInt(u32(data, 30));
        int associationType = u16(data, 42);
        if (associationType != 0) return null;

        PtpString filename = ptpString(data, 52);
        if (filename.value.isEmpty()) return null;
        if (filename.value.startsWith(".")) return null;

        CameraItem.MediaKind kind = classifyMediaKind(formatCode, filename.value);
        if (kind == null) return null;

        PtpString capturedAt = ptpString(data, filename.nextOffset);
        String displayDate = formatDisplayDate(capturedAt.value);
        long epochMs = parseCaptureEpochMs(capturedAt.value);

        return new CameraItem.Photo(
                handle,
                storageId,
                formatCode,
                filename.value,
                kind,
                size,
                width,
                height,
                displayDate,
                epochMs,
                protectedObject);
    }

    /**
     * Classify a PTP object as HEIF, RAW, or JPEG.
     *
     * Sony A1 reports .HIF with either ObjectFormatCode 0x3812 (HEIF),
     * 0x3800 (Undefined), or a vendor-specific code. Checking filename extension first
     * guarantees .HIF / .HEIF / .HEIC are never missed.
     */
    public static CameraItem.MediaKind classifyMediaKind(int formatCode, String filename) {
        if (filename == null || filename.isEmpty()) return null;
        String lower = filename.toLowerCase(Locale.ROOT);

        if (lower.endsWith(".hif") || lower.endsWith(".heif") || lower.endsWith(".heic")) {
            return CameraItem.MediaKind.HEIF;
        }
        if (lower.endsWith(".arw") || lower.endsWith(".dng")
                || lower.endsWith(".nef") || lower.endsWith(".nrw")
                || lower.endsWith(".cr3") || lower.endsWith(".cr2")
                || lower.endsWith(".raf") || lower.endsWith(".orf")
                || lower.endsWith(".rw2")) {
            return CameraItem.MediaKind.RAW;
        }
        if (lower.endsWith(".jpg") || lower.endsWith(".jpeg")) {
            return CameraItem.MediaKind.JPEG;
        }
        if (lower.endsWith(".mp4") || lower.endsWith(".mov")
                || lower.endsWith(".m4v") || lower.endsWith(".mts")
                || lower.endsWith(".m2ts")) {
            return CameraItem.MediaKind.VIDEO;
        }
        // Ignore known non-media sidecar / database files
        if (lower.endsWith(".xml")
                || lower.endsWith(".thm") || lower.endsWith(".bin") || lower.endsWith(".mdb")
                || lower.endsWith(".dat") || lower.endsWith(".bnp") || lower.endsWith(".inp")
                || lower.endsWith(".int") || lower.endsWith(".bdm") || lower.endsWith(".cpi")
                || lower.endsWith(".mpl")) {
            return null;
        }
        // Fallback to PTP ObjectFormatCode if filename had no recognized extension
        if (formatCode == FORMAT_HEIF) {
            return CameraItem.MediaKind.HEIF;
        }
        if (formatCode == FORMAT_SONY_ARW) {
            return CameraItem.MediaKind.RAW;
        }
        if (formatCode == FORMAT_EXIF_JPEG) {
            return CameraItem.MediaKind.JPEG;
        }
        if (formatCode == FORMAT_MP4 || formatCode == FORMAT_MPEG || formatCode == FORMAT_ASF) {
            return CameraItem.MediaKind.VIDEO;
        }
        return null;
    }

    public static String formatDisplayDate(String ptpDate) {
        if (ptpDate == null || ptpDate.length() < 8) return "—";
        String date = ptpDate.substring(0, 4) + "-"
                + ptpDate.substring(4, 6) + "-"
                + ptpDate.substring(6, 8);
        if (ptpDate.length() >= 15 && ptpDate.charAt(8) == 'T') {
            date += " " + ptpDate.substring(9, 11) + ":"
                    + ptpDate.substring(11, 13) + ":"
                    + ptpDate.substring(13, 15);
        }
        return date;
    }

    public static long parseCaptureEpochMs(String ptpDate) {
        if (ptpDate == null || ptpDate.length() < 8) return 0L;
        try {
            if (ptpDate.length() >= 15 && ptpDate.charAt(8) == 'T') {
                SimpleDateFormat fmt = new SimpleDateFormat("yyyyMMdd'T'HHmmss", Locale.US);
                fmt.setTimeZone(TimeZone.getDefault());
                Date d = fmt.parse(ptpDate.substring(0, 15));
                return d != null ? d.getTime() : 0L;
            }
            SimpleDateFormat fmt = new SimpleDateFormat("yyyyMMdd", Locale.US);
            fmt.setTimeZone(TimeZone.getDefault());
            Date d = fmt.parse(ptpDate.substring(0, 8));
            return d != null ? d.getTime() : 0L;
        } catch (ParseException ignored) {
            return 0L;
        }
    }

    private static String storageLabel(long id) {
        int slot = (int) ((id >>> 16) & 0xFFFFL);
        if (slot == 1) return "卡槽 1";
        if (slot == 2) return "卡槽 2";
        return String.format(Locale.ROOT, "存储卡 %08X", id);
    }

    private static int u16(byte[] data, int offset) {
        if (offset < 0 || offset + 2 > data.length) return 0;
        return (data[offset] & 0xff) | ((data[offset + 1] & 0xff) << 8);
    }

    private static long u32(byte[] data, int offset) {
        if (offset < 0 || offset + 4 > data.length) return 0;
        return (data[offset] & 0xffL)
                | ((data[offset + 1] & 0xffL) << 8)
                | ((data[offset + 2] & 0xffL) << 16)
                | ((data[offset + 3] & 0xffL) << 24);
    }

    private static long u64Saturated(byte[] data, int offset) {
        long low = u32(data, offset);
        long high = u32(data, offset + 4);
        if (high > 0x7fff_ffffL) return Long.MAX_VALUE;
        long value = (high << 32) | low;
        return value < 0 ? Long.MAX_VALUE : value;
    }

    private static PtpString ptpString(byte[] data, int offset) {
        if (offset < 0 || offset >= data.length) return new PtpString("", data.length);
        int charsWithNull = data[offset] & 0xff;
        if (charsWithNull == 0) return new PtpString("", offset + 1);
        int byteCount = Math.max(0, (charsWithNull - 1) * 2);
        int available = Math.max(0, Math.min(byteCount, data.length - offset - 1));
        available -= available % 2;
        String value = new String(data, offset + 1, available, StandardCharsets.UTF_16LE);
        int next = Math.min(data.length, offset + 1 + charsWithNull * 2);
        return new PtpString(value, next);
    }

    private static int safeCount(long requested, int availableBytes, int stride) {
        return (int) Math.min(Math.min(requested, Integer.MAX_VALUE), availableBytes / stride);
    }

    private static int saturatedInt(long value) {
        return value > Integer.MAX_VALUE ? Integer.MAX_VALUE : (int) value;
    }

    private static final class PtpString {
        final String value;
        final int nextOffset;

        PtpString(String value, int nextOffset) {
            this.value = value;
            this.nextOffset = nextOffset;
        }
    }

    private CameraStorageParser() {}
}
