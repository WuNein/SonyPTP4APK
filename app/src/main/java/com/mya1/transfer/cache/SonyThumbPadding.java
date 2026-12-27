package com.mya1.transfer.cache;

final class SonyThumbPadding {
    private SonyThumbPadding() {}

    static boolean isSonyHif(byte[] data) {
        if (data.length < 20 || data[4] != 'f' || data[5] != 't' || data[6] != 'y' || data[7] != 'p') {
            return false;
        }
        int end = java.nio.ByteBuffer.wrap(data).getInt();
        if (end > data.length || end > 256) return false;
        for (int i = 16; i + 4 <= end; i += 4) {
            if (data[i] == 'S' && data[i+1] == 'H' && data[i+2] == 'I' && data[i+3] == 'F') return true;
        }
        return false;
    }

    static boolean hasPadding(int[] tail) {
        // Row 175 must differ from the near-neutral padding on rows 176..211.
        return hasBand(tail, 320);
    }

    // The first line is image content. Ignore the transition line where HEVC
    // filtering mixes picture pixels with the grey padding.
    static boolean hasBand(int[] pixels, int lineLength) {
        int boundary = 0;
        int mismatch = 0;
        for (int i = 0; i < pixels.length; i++) {
            int rgb = pixels[i];
            if (Math.abs((rgb & 255) - 16) > 4 || Math.abs(((rgb >> 8) & 255) - 16) > 4
                    || Math.abs(((rgb >> 16) & 255) - 16) > 4) {
                if (i < lineLength) boundary++;
                else if (i < lineLength * 2) continue;
                else if (++mismatch > (pixels.length - 2 * lineLength) / 100) return false;
            }
        }
        return boundary >= lineLength / 10;
    }
}

