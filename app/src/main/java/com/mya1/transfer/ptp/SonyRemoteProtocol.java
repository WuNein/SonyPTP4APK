package com.mya1.transfer.ptp;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Date;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.TimeZone;

/**
 * Clean-room Java parser for ISO 15740 DeviceInfo (0x1001) and Sony Camera Remote Command
 * RemoteTransfer responses (0x923B date list, 0x923C paginated contents info list).
 */
public final class SonyRemoteProtocol {
    public static final int OP_GET_DEVICE_INFO = 0x1001;
    public static final int OP_SDIO_CONNECT = 0x9201;
    public static final int OP_SDIO_GET_EXT_DEVICE_INFO = 0x9202;
    public static final int OP_SDIO_SET_CONTENTS_TRANSFER_MODE = 0x9212;
    public static final int OP_REMOTE_GET_DATE_LIST = 0x923B;
    public static final int OP_REMOTE_GET_CONTENTS_LIST = 0x923C;
    public static final int OP_REMOTE_GET_CONTENTS_DATA = 0x923D;
    public static final int OP_REMOTE_GET_COMPRESSED_DATA = 0x923E;

    public static final int SDIO_PROTOCOL_V3 = 0x012C;
    public static final int SDIO_PROTOCOL_V2 = 0x00C8;

    private static final int CONTENTS_HEADER_BYTES = 0x90;
    private static final int UMID_BYTES = 32;
    private static final int VIDEO_PARAMS_BYTES = 0x4C;
    private static final int AUDIO_PARAMS_BYTES = 0x10;
    private static final int MAX_CONTENT_COUNT = 100_000;

    public static final class DeviceInfo {
        public final String manufacturer;
        public final String model;
        public final Set<Integer> operations;

        public DeviceInfo(String manufacturer, String model, Set<Integer> operations) {
            this.manufacturer = manufacturer;
            this.model = model;
            this.operations = Collections.unmodifiableSet(operations);
        }

        public boolean supportsSonySdio() {
            return operations.contains(OP_SDIO_CONNECT);
        }

        public boolean supportsRemoteTransfer() {
            return operations.contains(OP_REMOTE_GET_DATE_LIST)
                    && operations.contains(OP_REMOTE_GET_CONTENTS_LIST)
                    && operations.contains(OP_REMOTE_GET_CONTENTS_DATA)
                    && operations.contains(OP_REMOTE_GET_COMPRESSED_DATA);
        }

        public boolean supportsLegacyContentsTransfer() {
            return operations.contains(OP_SDIO_SET_CONTENTS_TRANSFER_MODE);
        }
    }

    public static final class ContentsPage {
        public final List<CameraItem.Photo> photos;
        public final int contentCount;
        public final long lastCreatedUtcMs;

        public ContentsPage(List<CameraItem.Photo> photos, int contentCount, long lastCreatedUtcMs) {
            this.photos = photos;
            this.contentCount = contentCount;
            this.lastCreatedUtcMs = lastCreatedUtcMs;
        }
    }

    /** Parses standard ISO 15740 DeviceInfo (0x1001) dataset. */
    public static DeviceInfo parseDeviceInfo(byte[] data) {
        if (data == null || data.length < 12) {
            return new DeviceInfo("", "", Collections.emptySet());
        }
        int offset = 0;
        offset += 2; // standardVersion
        offset += 4; // vendorExtensionId
        offset += 2; // vendorExtensionVersion
        offset = skipPtpString(data, offset); // vendorExtensionDesc
        offset += 2; // functionalMode

        Set<Integer> ops = new HashSet<>();
        int[] opsRead = readU16Array(data, offset, ops);
        offset = opsRead[0];
        offset = skipU16Array(data, offset); // eventsSupported
        offset = skipU16Array(data, offset); // devicePropertiesSupported
        offset = skipU16Array(data, offset); // captureFormats
        offset = skipU16Array(data, offset); // imageFormats

        PtpStr mfg = readPtpString(data, offset);
        PtpStr model = readPtpString(data, mfg.nextOffset);
        return new DeviceInfo(mfg.value, model.value, ops);
    }

    /** Parses Sony 0x923B (GetCapturedDateList): [int32 count][count * int64 utcMs]. */
    public static List<Long> parseCapturedDateList(byte[] data) {
        if (data == null || data.length < 4) return Collections.emptyList();
        ByteBuffer buf = ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN);
        int count = buf.getInt();
        if (count <= 0 || buf.remaining() < (long) count * 8L) {
            return Collections.emptyList();
        }
        List<Long> dates = new ArrayList<>(count);
        for (int i = 0; i < count; i++) {
            dates.add(buf.getLong());
        }
        return dates;
    }

    /**
     * Parses Sony 0x923C (GetContentsInfoList) response for a given card slot (1 or 2).
     */
    public static ContentsPage parseContentsInfoList(byte[] data, int slot) {
        if (data == null || data.length < CONTENTS_HEADER_BYTES + 4) {
            return new ContentsPage(Collections.emptyList(), 0, 0L);
        }
        ByteBuffer buf = ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN);
        buf.position(CONTENTS_HEADER_BYTES);
        int contentCount = buf.getInt();
        if (contentCount <= 0 || contentCount > MAX_CONTENT_COUNT) {
            return new ContentsPage(Collections.emptyList(), 0, 0L);
        }

        List<CameraItem.Photo> photos = new ArrayList<>(Math.min(contentCount, 256));
        long lastCreatedUtcMs = 0L;
        long slotStorageId = (((long) slot) << 16) | 0x0001L;

        for (int i = 0; i < contentCount; i++) {
            if (buf.remaining() < 68) break;
            buf.getInt(); // contentType (1=still, 4=movie)
            long contentId = buf.getInt() & 0xFFFFFFFFL;
            buf.getInt(); // dirNumber
            buf.getInt(); // fileNumber
            buf.getInt(); // groupType
            buf.getInt(); // groupId
            buf.getInt(); // representative
            long createdUtcMs = buf.getLong();
            buf.getLong(); // modifiedUtcMs
            long createdLocalMs = buf.getLong();
            buf.getLong(); // modifiedLocalMs
            buf.getInt(); // rating
            boolean protectedObj = buf.getInt() != 0;
            buf.getInt(); // reserved

            lastCreatedUtcMs = createdUtcMs;

            int shotMarkCount = buf.getInt();
            if (shotMarkCount < 0 || buf.remaining() < shotMarkCount) break;
            buf.position(buf.position() + shotMarkCount);

            if (buf.remaining() < 4) break;
            int fileCount = buf.getInt();
            long displayMs = createdLocalMs > 0 ? createdLocalMs : createdUtcMs;
            String displayDate = formatUtcMillisAsDisplay(displayMs);

            for (int f = 0; f < fileCount; f++) {
                if (buf.remaining() < 8) return new ContentsPage(photos, contentCount, lastCreatedUtcMs);
                int fileId = buf.getInt() & 0xFFFF;
                int pathLen = buf.getInt();
                if (pathLen < 0 || buf.remaining() < pathLen) {
                    return new ContentsPage(photos, contentCount, lastCreatedUtcMs);
                }
                byte[] pathBytes = new byte[pathLen];
                buf.get(pathBytes);
                String fullPath = stripNulls(new String(pathBytes, StandardCharsets.UTF_8));
                String filename = extractFileName(fullPath, contentId, fileId);

                if (buf.remaining() < 12 + UMID_BYTES + 4) {
                    return new ContentsPage(photos, contentCount, lastCreatedUtcMs);
                }
                int formatCode = buf.getInt();
                long sizeBytes = buf.getLong();
                buf.position(buf.position() + UMID_BYTES);

                int width = 0;
                int height = 0;
                int hasImageParams = buf.getInt();
                if (hasImageParams != 0) {
                    if (buf.remaining() < 8) return new ContentsPage(photos, contentCount, lastCreatedUtcMs);
                    width = buf.getInt();
                    height = buf.getInt();
                }

                if (buf.remaining() < 4) return new ContentsPage(photos, contentCount, lastCreatedUtcMs);
                int hasVideoParams = buf.getInt();
                if (hasVideoParams != 0) {
                    if (buf.remaining() < VIDEO_PARAMS_BYTES) {
                        return new ContentsPage(photos, contentCount, lastCreatedUtcMs);
                    }
                    buf.position(buf.position() + VIDEO_PARAMS_BYTES);
                }

                if (buf.remaining() < 4) return new ContentsPage(photos, contentCount, lastCreatedUtcMs);
                int hasAudioParams = buf.getInt();
                if (hasAudioParams != 0) {
                    if (buf.remaining() < AUDIO_PARAMS_BYTES) {
                        return new ContentsPage(photos, contentCount, lastCreatedUtcMs);
                    }
                    buf.position(buf.position() + AUDIO_PARAMS_BYTES);
                }

                CameraItem.MediaKind kind = CameraStorageParser.classifyMediaKind(formatCode, filename);
                if (kind == null) continue;

                long syntheticHandle = (((long) (slot & 0x03)) << 48)
                        | (((long) (fileId & 0xFFFF)) << 32)
                        | (contentId & 0xFFFFFFFFL);

                photos.add(new CameraItem.Photo(
                        syntheticHandle,
                        slotStorageId,
                        formatCode,
                        filename,
                        kind,
                        sizeBytes,
                        width,
                        height,
                        displayDate,
                        createdUtcMs > 0 ? createdUtcMs : displayMs,
                        protectedObj,
                        true,
                        slot,
                        contentId,
                        fileId));
            }
        }
        return new ContentsPage(photos, contentCount, lastCreatedUtcMs);
    }

    private static String extractFileName(String fullPath, long contentId, int fileId) {
        if (fullPath != null && !fullPath.isEmpty()) {
            int slash = Math.max(fullPath.lastIndexOf('/'), fullPath.lastIndexOf('\\'));
            String name = slash >= 0 ? fullPath.substring(slash + 1) : fullPath;
            if (!name.trim().isEmpty()) return name.trim();
        }
        return "IMG_" + contentId + "_" + fileId;
    }

    private static String stripNulls(String s) {
        int end = s.length();
        while (end > 0 && s.charAt(end - 1) == '\u0000') end--;
        return s.substring(0, end);
    }

    private static String formatUtcMillisAsDisplay(long ms) {
        if (ms <= 0L) return "—";
        SimpleDateFormat fmt = new SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US);
        fmt.setTimeZone(TimeZone.getTimeZone("UTC"));
        return fmt.format(new Date(ms));
    }

    private static int[] readU16Array(byte[] data, int offset, Set<Integer> out) {
        if (offset < 0 || offset + 4 > data.length) return new int[]{data.length};
        long count = u32(data, offset);
        int pos = offset + 4;
        int safeCount = (int) Math.min(count, Math.max(0, (data.length - pos) / 2));
        for (int i = 0; i < safeCount; i++) {
            int val = (data[pos] & 0xFF) | ((data[pos + 1] & 0xFF) << 8);
            if (out != null) out.add(val);
            pos += 2;
        }
        return new int[]{pos};
    }

    private static int skipU16Array(byte[] data, int offset) {
        return readU16Array(data, offset, null)[0];
    }

    private static int skipPtpString(byte[] data, int offset) {
        return readPtpString(data, offset).nextOffset;
    }

    private static PtpStr readPtpString(byte[] data, int offset) {
        if (offset < 0 || offset >= data.length) return new PtpStr("", data.length);
        int charsWithNull = data[offset] & 0xFF;
        if (charsWithNull == 0) return new PtpStr("", offset + 1);
        int byteCount = Math.max(0, (charsWithNull - 1) * 2);
        int avail = Math.max(0, Math.min(byteCount, data.length - offset - 1));
        avail -= avail % 2;
        String value = new String(data, offset + 1, avail, StandardCharsets.UTF_16LE);
        int next = Math.min(data.length, offset + 1 + charsWithNull * 2);
        return new PtpStr(value, next);
    }

    private static long u32(byte[] data, int offset) {
        return (data[offset] & 0xFFL)
                | ((data[offset + 1] & 0xFFL) << 8)
                | ((data[offset + 2] & 0xFFL) << 16)
                | ((data[offset + 3] & 0xFFL) << 24);
    }

    private static final class PtpStr {
        final String value;
        final int nextOffset;

        PtpStr(String value, int nextOffset) {
            this.value = value;
            this.nextOffset = nextOffset;
        }
    }

    private SonyRemoteProtocol() {}
}
