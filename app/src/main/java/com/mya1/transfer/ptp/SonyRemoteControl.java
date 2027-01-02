package com.mya1.transfer.ptp;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * Clean-room Java codec for Sony PC Remote Live View (0xFFFFC002) and
 * SDIO Extended Device Properties (0x9209 read, 0x9205 set, 0x9207 control).
 */
public final class SonyRemoteControl {
    public static final int OP_SET_EXT_PROP = 0x9205;
    public static final int OP_CONTROL_DEVICE = 0x9207;
    public static final int OP_GET_ALL_EXT_PROPS = 0x9209;
    public static final long LIVE_VIEW_HANDLE = 0xFFFFC002L;

    // Key Sony property codes
    public static final int PROP_F_NUMBER = 0x5007;
    public static final int PROP_SHUTTER_SPEED = 0xD20D;
    public static final int PROP_EXPOSURE_BIAS = 0xD20E;
    public static final int PROP_BATTERY_LEVEL = 0xD218;
    public static final int PROP_FOCUS_MODE = 0xD21B;
    public static final int PROP_ISO = 0xD21E;
    public static final int PROP_RECORDING_STATE = 0xD21F;
    public static final int PROP_FOCUS_AREA_V3 = 0xD226;
    public static final int PROP_FOCUS_AREA_LEGACY = 0xD22C;
    public static final int PROP_FOCUS_AREA = PROP_FOCUS_AREA_V3;

    // Control codes (0x9207)
    public static final int CTRL_SHUTTER_S1 = 0xD2C1;
    public static final int CTRL_SHUTTER_S2 = 0xD2C2;
    public static final int CTRL_MOVIE_RECORD = 0xD2C8;
    public static final int CTRL_AF_AREA_POSITION = 0xD2DC;
    public static final int CTRL_REMOTE_TOUCH = 0xD2E4;
    public static final int CTRL_REMOTE_TOUCH_CANCEL = 0xD2E5;

    public static final int DTC_INT8 = 0x0001;
    public static final int DTC_UINT8 = 0x0002;
    public static final int DTC_INT16 = 0x0003;
    public static final int DTC_UINT16 = 0x0004;
    public static final int DTC_INT32 = 0x0005;
    public static final int DTC_UINT32 = 0x0006;
    public static final int DTC_INT64 = 0x0007;
    public static final int DTC_UINT64 = 0x0008;
    public static final int DTC_STR = 0xFFFF;

    public static final class ExtProp {
        public final int code;
        public final int dataType;
        public final boolean writable;
        public final int enabledState; // 0=disabled, 1=enabled, 2=display-only
        public final long currentValue;
        public final List<Long> enumValues;

        public ExtProp(
                int code,
                int dataType,
                boolean writable,
                int enabledState,
                long currentValue,
                List<Long> enumValues) {
            this.code = code;
            this.dataType = dataType;
            this.writable = writable;
            this.enabledState = enabledState;
            this.currentValue = currentValue;
            this.enumValues = Collections.unmodifiableList(enumValues);
        }

        public boolean isAdjustable() {
            return writable && enabledState == 1 && !enumValues.isEmpty();
        }
    }

    public static final class CameraHud {
        public final Map<Integer, ExtProp> props;

        public CameraHud(Map<Integer, ExtProp> props) {
            this.props = Collections.unmodifiableMap(props);
        }

        public ExtProp get(int propCode) {
            return props.get(propCode);
        }

        public String apertureText() {
            ExtProp p = props.get(PROP_F_NUMBER);
            return p != null ? formatAperture(p.currentValue) : "F--";
        }

        public String shutterText() {
            ExtProp p = props.get(PROP_SHUTTER_SPEED);
            return p != null ? formatShutter(p.currentValue) : "--";
        }

        public String isoText() {
            ExtProp p = props.get(PROP_ISO);
            return p != null ? formatIso(p.currentValue) : "ISO --";
        }

        public String evText() {
            ExtProp p = props.get(PROP_EXPOSURE_BIAS);
            return p != null ? formatEv(p.currentValue) : "0.0 EV";
        }

        public String focusModeText() {
            ExtProp p = props.get(PROP_FOCUS_MODE);
            return p != null ? formatFocusMode(p.currentValue) : "AF";
        }

        public ExtProp getFocusAreaProp() {
            ExtProp legacy = props.get(PROP_FOCUS_AREA_LEGACY);
            if (legacy != null) return legacy;
            return props.get(PROP_FOCUS_AREA_V3);
        }

        public String focusAreaText() {
            ExtProp p = getFocusAreaProp();
            return p != null ? formatFocusArea(p.currentValue) : "对焦区";
        }

        public String batteryText() {
            ExtProp p = props.get(PROP_BATTERY_LEVEL);
            if (p == null) return "";
            long pct = p.currentValue;
            if (pct >= 0 && pct <= 100) return pct + "%";
            return "";
        }

        public boolean isRecording() {
            ExtProp p = props.get(PROP_RECORDING_STATE);
            return p != null && p.currentValue == 2L;
        }
    }

    /**
     * Extracts the embedded JPEG image bytes from Sony's 0xFFFFC002 Live View payload.
     */
    public static byte[] extractLiveViewJpeg(byte[] payload) {
        if (payload == null) return null;
        JpegSlice jpeg = findJpeg(payload, 0, payload.length);
        if (jpeg == null) return null;
        if (jpeg.length == payload.length) return payload;
        return Arrays.copyOfRange(payload, jpeg.offset, jpeg.offset + jpeg.length);
    }

    /** Valid until the owner recycles the corresponding LiveViewBuffer. */
    public record JpegSlice(byte[] data, int offset, int length) {}

    static JpegSlice findJpeg(byte[] data, int base, int length) {
        if (length < 16 || base < 0 || base > data.length - length) return null;
        int end = base + length;
        if (data[base] == (byte)0xff && data[base+1] == (byte)0xd8)
            return new JpegSlice(data,base,length);

        ByteBuffer hdr = ByteBuffer.wrap(data, base, 8).order(ByteOrder.LITTLE_ENDIAN);
        int offset = hdr.getInt(), size = hdr.getInt();
        // Subtract before comparing, so malformed offsets cannot overflow.
        if (offset >= 8 && size > 64 && offset <= length - size
                && data[base+offset] == (byte)0xff && data[base+offset+1] == (byte)0xd8)
            return new JpegSlice(data, base+offset, size);

        // Scan only bytes received this transaction, never an old frame in spare capacity.
        for (int i=base; i<end-3; i++) {
            if (data[i] != (byte)0xff || data[i+1] != (byte)0xd8 || data[i+2] != (byte)0xff) continue;
            for (int j=end-2; j>i+2; j--) {
                if (data[j] == (byte)0xff && data[j+1] == (byte)0xd9)
                    return new JpegSlice(data,i,j+2-i);
            }
            return new JpegSlice(data,i,end-i);
        }
        return null;
    }

    /**
     * Parses Sony 0x9209 (SDIO_GetAllExtDevicePropInfo) binary payload into property descriptors.
     * Supports Sony Protocol v3 secondary enum lists.
     */
    public static CameraHud parseAllExtProps(byte[] data) {
        Map<Integer, ExtProp> map = new LinkedHashMap<>();
        if (data == null || data.length < 12) {
            return new CameraHud(map);
        }
        ByteBuffer buf = ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN);
        buf.position(8); // 8-byte Sony property block header

        while (buf.remaining() >= 6) {
            int code = buf.getShort() & 0xFFFF;
            int dataType = buf.getShort() & 0xFFFF;
            boolean writable = (buf.get() & 0xFF) != 0;
            int enabled = buf.get() & 0xFF;

            if (!skipOrReadSupported(dataType)) {
                break;
            }

            long[] factoryVal = readTypedValue(buf, dataType);
            if (factoryVal == null) break;
            long[] currentVal = readTypedValue(buf, dataType);
            if (currentVal == null) break;

            if (buf.remaining() < 1) break;
            int formFlag = buf.get() & 0xFF;
            List<Long> enums = new ArrayList<>();

            if (formFlag == 1) {
                // Range: min, max, step
                long[] min = readTypedValue(buf, dataType);
                long[] max = readTypedValue(buf, dataType);
                long[] step = readTypedValue(buf, dataType);
                if (min == null || max == null || step == null) break;
                if (step[0] > 0 && max[0] >= min[0] && (max[0] - min[0]) / step[0] <= 200) {
                    for (long v = min[0]; v <= max[0]; v += step[0]) {
                        enums.add(v);
                    }
                }
            } else if (formFlag == 2) {
                if (buf.remaining() < 2) break;
                int primaryCount = buf.getShort() & 0xFFFF;
                List<Long> primary = new ArrayList<>(Math.min(primaryCount, 128));
                boolean ok = true;
                for (int i = 0; i < primaryCount; i++) {
                    long[] val = readTypedValue(buf, dataType);
                    if (val == null) {
                        ok = false;
                        break;
                    }
                    primary.add(val[0]);
                }
                if (!ok) break;

                // Sony Mode 3 quirk: secondary "currently enabled" enum list follows primary list
                List<Long> secondary = null;
                if (buf.remaining() >= 2) {
                    int savedPos = buf.position();
                    int peekCount = buf.getShort() & 0xFFFF;
                    int elemBytes = scalarByteSize(dataType);
                    if (peekCount < 0x0200 && elemBytes > 0
                            && buf.remaining() >= (long) peekCount * elemBytes) {
                        List<Long> secList = new ArrayList<>(peekCount);
                        boolean secOk = true;
                        for (int i = 0; i < peekCount; i++) {
                            long[] val = readTypedValue(buf, dataType);
                            if (val == null) {
                                secOk = false;
                                break;
                            }
                            secList.add(val[0]);
                        }
                        if (secOk) {
                            secondary = secList;
                        } else {
                            buf.position(savedPos);
                        }
                    } else {
                        buf.position(savedPos);
                    }
                }
                enums = (secondary != null && !secondary.isEmpty()) ? secondary : primary;
            }

            map.put(code, new ExtProp(code, dataType, writable, enabled, currentVal[0], enums));
        }

        return new CameraHud(map);
    }

    public static byte[] encodeTypedValue(int dataType, long value) {
        switch (dataType) {
            case DTC_INT8:
            case DTC_UINT8:
                return new byte[]{(byte) (value & 0xFF)};
            case DTC_INT16:
            case DTC_UINT16:
                return ByteBuffer.allocate(2).order(ByteOrder.LITTLE_ENDIAN)
                        .putShort((short) value).array();
            case DTC_INT32:
            case DTC_UINT32:
                return ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN)
                        .putInt((int) value).array();
            case DTC_INT64:
            case DTC_UINT64:
                return ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN)
                        .putLong(value).array();
            default:
                return ByteBuffer.allocate(2).order(ByteOrder.LITTLE_ENDIAN)
                        .putShort((short) value).array();
        }
    }

    public static String formatPropValue(int propCode, long value) {
        switch (propCode) {
            case PROP_F_NUMBER:
                return formatAperture(value);
            case PROP_SHUTTER_SPEED:
                return formatShutter(value);
            case PROP_ISO:
                return formatIso(value);
            case PROP_EXPOSURE_BIAS:
                return formatEv(value);
            case PROP_FOCUS_MODE:
                return formatFocusMode(value);
            case PROP_FOCUS_AREA_V3:
            case PROP_FOCUS_AREA_LEGACY:
                return formatFocusArea(value);
            default:
                return String.valueOf(value);
        }
    }

    public static String formatAperture(long raw) {
        if (raw <= 0 || raw == 0xFFFF) return "F--";
        double f = raw / 100.0;
        if (Math.abs(f - Math.round(f)) < 0.05) {
            return String.format(Locale.US, "F%d", Math.round(f));
        }
        return String.format(Locale.US, "F%.1f", f);
    }

    public static String formatShutter(long raw) {
        if (raw == 0L) return "BULB";
        long num = (raw >>> 16) & 0xFFFFL;
        long den = raw & 0xFFFFL;
        if (den == 0L) return "BULB";
        if (num == 1L && den > 1L) {
            return "1/" + den;
        }
        if (num == 10L && den == 1L) return "10\"";
        double sec = (double) num / den;
        if (sec >= 1.0 && Math.abs(sec - Math.round(sec)) < 0.05) {
            return Math.round(sec) + "\"";
        }
        if (sec >= 0.3) {
            return String.format(Locale.US, "%.1f\"", sec);
        }
        return num + "/" + den;
    }

    public static String formatIso(long raw) {
        long iso = raw & 0x00FFFFFFL;
        if (iso == 0x00FFFFFFL || iso == 0L) return "ISO AUTO";
        return "ISO " + iso;
    }

    public static String formatEv(long raw) {
        double ev = raw / 1000.0;
        if (Math.abs(ev) < 0.05) return "0.0 EV";
        return String.format(Locale.US, "%+.1f EV", ev);
    }

    public static String formatFocusMode(long raw) {
        switch ((int) raw) {
            case 0x0001: return "MF";
            case 0x0002: return "AF-S";
            case 0x0003: return "AF-C";
            case 0x0004: return "AF-A";
            case 0x0006: return "DMF";
            default: return "AF";
        }
    }

    public static String formatFocusArea(long raw) {
        switch ((int) raw) {
            case 0x0001: return "广域";
            case 0x0002: return "区";
            case 0x0003: return "中间";
            case 0x0101: return "点 S";
            case 0x0102: return "点 M";
            case 0x0103: return "点 L";
            case 0x0104: return "扩展点";
            case 0x0201: return "跟踪:广域";
            case 0x0202: return "跟踪:区";
            case 0x0203: return "跟踪:中间";
            case 0x0204: return "跟踪:点S";
            case 0x0205: return "跟踪:点M";
            case 0x0206: return "跟踪:点L";
            case 0x0207: return "跟踪:扩展点";
            default: return String.format(Locale.US, "区 0x%X", raw);
        }
    }

    static int touchControl(long activeFocusArea) {
        // On Sony A1 (ILCE-1 fw 2.00):
        // - Spot / Expanded Spot / Tracking:Spot move directly via 0x9207/0xD2DC (AFAreaPosition).
        // - Zone (0x0002), Tracking:Zone (0x0202), Wide (0x0001), Center (0x0003) ignore 0xD2DC;
        //   use 0x9207/0xD2E4 (RemoteTouch) for tap-to-focus/track + D-pad 0xD2CD..0xD2D0 for zone box.
        boolean preferRemoteTouch = (activeFocusArea == 0x0001L
                || activeFocusArea == 0x0002L
                || activeFocusArea == 0x0003L
                || activeFocusArea == 0x0201L
                || activeFocusArea == 0x0202L
                || activeFocusArea == 0x0203L);

        // Position changes must not initiate tracking or half-press the shutter.
        return preferRemoteTouch ? SonyRemoteControl.CTRL_REMOTE_TOUCH
                : SonyRemoteControl.CTRL_AF_AREA_POSITION;
    }

    /** Packs normalized (0..1, 0..1) tap coordinates into Sony's 640x480 uint32 ((x << 16) | y). */
    public static long packTouchCoordinates(float normX, float normY) {
        int x = Math.max(0, Math.min(639, Math.round(normX * 639f)));
        int y = Math.max(0, Math.min(479, Math.round(normY * 479f)));
        return (((long) x) << 16) | ((long) y & 0xFFFFL);
    }

    private static boolean skipOrReadSupported(int dataType) {
        if (scalarByteSize(dataType) > 0) return true;
        if (dataType == DTC_STR) return true;
        return (dataType & 0x4000) != 0 && scalarByteSize(dataType & 0x0FFF) > 0;
    }

    private static int scalarByteSize(int dataType) {
        switch (dataType) {
            case DTC_INT8:
            case DTC_UINT8:
                return 1;
            case DTC_INT16:
            case DTC_UINT16:
                return 2;
            case DTC_INT32:
            case DTC_UINT32:
                return 4;
            case DTC_INT64:
            case DTC_UINT64:
                return 8;
            default:
                return 0;
        }
    }

    private static long[] readTypedValue(ByteBuffer buf, int dataType) {
        if (dataType == DTC_STR) {
            if (buf.remaining() < 1) return null;
            int len = buf.get() & 0xFF;
            int bytes = len * 2;
            if (buf.remaining() < bytes) return null;
            buf.position(buf.position() + bytes);
            return new long[]{0L};
        }
        if ((dataType & 0x4000) != 0) {
            int elemSize = scalarByteSize(dataType & 0x0FFF);
            if (elemSize <= 0 || buf.remaining() < 4) return null;
            long count = buf.getInt() & 0xFFFFFFFFL;
            long totalBytes = count * elemSize;
            if (totalBytes < 0 || totalBytes > buf.remaining()) return null;
            buf.position(buf.position() + (int) totalBytes);
            return new long[]{0L};
        }
        switch (dataType) {
            case DTC_INT8:
                if (buf.remaining() < 1) return null;
                return new long[]{buf.get()};
            case DTC_UINT8:
                if (buf.remaining() < 1) return null;
                return new long[]{buf.get() & 0xFFL};
            case DTC_INT16:
                if (buf.remaining() < 2) return null;
                return new long[]{buf.getShort()};
            case DTC_UINT16:
                if (buf.remaining() < 2) return null;
                return new long[]{buf.getShort() & 0xFFFFL};
            case DTC_INT32:
                if (buf.remaining() < 4) return null;
                return new long[]{buf.getInt()};
            case DTC_UINT32:
                if (buf.remaining() < 4) return null;
                return new long[]{buf.getInt() & 0xFFFFFFFFL};
            case DTC_INT64:
            case DTC_UINT64:
                if (buf.remaining() < 8) return null;
                return new long[]{buf.getLong()};
            default:
                return null;
        }
    }

    private SonyRemoteControl() {}
}
