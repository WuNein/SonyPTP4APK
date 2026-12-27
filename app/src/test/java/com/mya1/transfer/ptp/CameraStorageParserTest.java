package com.mya1.transfer.ptp;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;

import org.junit.Test;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;

public final class CameraStorageParserTest {

    @Test
    public void sonyHifRecognizedAcrossAllFormatCodes() {
        assertEquals(CameraItem.MediaKind.HEIF,
                CameraStorageParser.classifyMediaKind(0x3812, "DSC00001.HIF"));
        assertEquals(CameraItem.MediaKind.HEIF,
                CameraStorageParser.classifyMediaKind(0x3800, "DSC00002.HIF"));
        assertEquals(CameraItem.MediaKind.HEIF,
                CameraStorageParser.classifyMediaKind(0xB999, "dsc00003.hif"));
        assertEquals(CameraItem.MediaKind.HEIF,
                CameraStorageParser.classifyMediaKind(0x3800, "IMG_1000.heif"));
        assertEquals(CameraItem.MediaKind.RAW,
                CameraStorageParser.classifyMediaKind(0x3800, "DSC00001.ARW"));
        assertEquals(CameraItem.MediaKind.JPEG,
                CameraStorageParser.classifyMediaKind(0x3801, "DSC00001.JPG"));
        assertNull(CameraStorageParser.classifyMediaKind(0x3800, "DSC00001.XML"));
        assertEquals(CameraItem.MediaKind.VIDEO,
                CameraStorageParser.classifyMediaKind(0xB982, "C0001.MP4"));
    }

    @Test
    public void parseObjectInfoAndRenameHifToHeifOnExport() {
        byte[] dataset = buildObjectInfo(
                0x00010001L,
                0x3800, // Sony firmware reporting Undefined for .HIF
                24_500_000L,
                8640,
                5760,
                0,
                "DSC01234.HIF",
                "20261226T201530");

        CameraItem.Photo photo = CameraStorageParser.parseObjectInfo(0x00000042L, dataset);
        assertNotNull(photo);
        assertEquals(CameraItem.MediaKind.HEIF, photo.kind);
        assertEquals("DSC01234.HIF", photo.filename);
        assertEquals("DSC01234.heif", photo.exportFilename());
        assertEquals("image/heif", photo.exportMimeType());
        assertEquals("2026-12-26 20:15:30", photo.capturedAtDisplay);
        assertEquals(8640, photo.width);
        assertEquals(5760, photo.height);
    }

    @Test
    public void rawPlusHeifPairingAndSharedThumbDeduplication() {
        CameraItem.Photo hif = new CameraItem.Photo(
                101L, 0x00010001L, 0x3800, "DSC08888.HIF",
                CameraItem.MediaKind.HEIF, 22_000_000L, 8640, 5760, "2026-12-26 20:00:00", 1000L, false);
        CameraItem.Photo arw = new CameraItem.Photo(
                102L, 0x00010001L, 0xB101, "DSC08888.ARW",
                CameraItem.MediaKind.RAW, 105_000_000L, 8640, 5760, "2026-12-26 20:00:00", 1000L, false);

        CameraItem.Snapshot snapshot = new CameraItem.Snapshot(
                "054c_0d42", "Sony A1", Collections.emptyList(), Arrays.asList(arw, hif));

        // Shared thumbnail key matches across HIF & ARW and prefers HIF handle (101)
        assertEquals(hif.sharedThumbKey("054c_0d42"), arw.sharedThumbKey("054c_0d42"));
        assertEquals(101L, snapshot.preferredThumbHandleFor(arw));
        assertEquals(101L, snapshot.preferredThumbHandleFor(hif));

        // Grouped entries collapse RAW + HEIF into 1 paired card
        List<CameraItem.GalleryEntry> grouped = CameraItem.buildEntries(
                snapshot.photos, null, true);
        assertEquals(1, grouped.size());
        assertTrue(grouped.get(0).isPaired());
        assertEquals("HIF+RAW", grouped.get(0).badgeText());
        assertEquals(101L, grouped.get(0).primary.handle);
        assertEquals(102L, grouped.get(0).companionRaw.handle);
    }

    @Test
    public void sonyProfileNormalizationRecognizesA1AndA1II() {
        assertEquals("Sony A1",
                SonyCameraProfiles.resolveByName(0x054c, "ILCE-1").displayName);
        assertEquals("Sony A1 II",
                SonyCameraProfiles.resolveByName(0x054c, "ILCE-1M2").displayName);
        assertEquals("Sony A7C II",
                SonyCameraProfiles.resolveByName(0x054c, "ILCE-7CM2").displayName);
    }

    private static byte[] buildObjectInfo(
            long storageId,
            int format,
            long size,
            int width,
            int height,
            int associationType,
            String filename,
            String captureDate) {
        byte[] fnBytes = ptpStringBytes(filename);
        byte[] dateBytes = ptpStringBytes(captureDate);
        ByteBuffer buf = ByteBuffer.allocate(52 + fnBytes.length + dateBytes.length)
                .order(ByteOrder.LITTLE_ENDIAN);
        buf.putInt((int) storageId);          // 0
        buf.putShort((short) format);         // 4
        buf.putShort((short) 0);              // 6 protection
        buf.putInt((int) size);               // 8
        buf.putShort((short) 0);              // 12 thumb format
        buf.putInt(0);                        // 14 thumb compressed size
        buf.putInt(0);                        // 18 thumb width
        buf.putInt(0);                        // 22 thumb height
        buf.putInt(width);                    // 26 image pix width
        buf.putInt(height);                   // 30 image pix height
        buf.putInt(10);                       // 34 bit depth
        buf.putInt(0);                        // 38 parent object
        buf.putShort((short) associationType);// 42 association type
        buf.putInt(0);                        // 44 association desc
        buf.putInt(0);                        // 48 sequence number
        buf.put(fnBytes);
        buf.put(dateBytes);
        return buf.array();
    }

    private static byte[] ptpStringBytes(String text) {
        byte[] utf16 = text.getBytes(StandardCharsets.UTF_16LE);
        ByteBuffer buf = ByteBuffer.allocate(1 + utf16.length + 2).order(ByteOrder.LITTLE_ENDIAN);
        buf.put((byte) (text.length() + 1));
        buf.put(utf16);
        buf.putShort((short) 0);
        return buf.array();
    }
}
