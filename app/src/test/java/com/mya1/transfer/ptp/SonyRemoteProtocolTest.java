package com.mya1.transfer.ptp;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

import org.junit.Test;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.List;

public final class SonyRemoteProtocolTest {

    @Test
    public void parsesDeviceInfoAndDetectsRemoteTransfer() {
        ByteBuffer buf = ByteBuffer.allocate(128).order(ByteOrder.LITTLE_ENDIAN);
        buf.putShort((short) 100); // std version
        buf.putInt(0x11);          // vendor ext id (Sony)
        buf.putShort((short) 100); // vendor ext ver
        buf.put((byte) 0);         // vendor ext desc (empty)
        buf.putShort((short) 0);   // functional mode
        // operationsSupported (5 ops)
        buf.putInt(5);
        buf.putShort((short) 0x9201);
        buf.putShort((short) 0x923B);
        buf.putShort((short) 0x923C);
        buf.putShort((short) 0x923D);
        buf.putShort((short) 0x923E);
        // 4 empty u16 arrays (events, props, captureFormats, imageFormats)
        buf.putInt(0);
        buf.putInt(0);
        buf.putInt(0);
        buf.putInt(0);
        // manufacturer = "Sony"
        putPtpString(buf, "Sony");
        // model = "ILCE-1"
        putPtpString(buf, "ILCE-1");

        byte[] raw = new byte[buf.position()];
        buf.flip();
        buf.get(raw);

        SonyRemoteProtocol.DeviceInfo info = SonyRemoteProtocol.parseDeviceInfo(raw);
        assertEquals("Sony", info.manufacturer);
        assertEquals("ILCE-1", info.model);
        assertTrue(info.supportsSonySdio());
        assertTrue(info.supportsRemoteTransfer());
    }

    @Test
    public void parsesCapturedDateListAndContentsInfoWithHif() {
        ByteBuffer dateBuf = ByteBuffer.allocate(4 + 16).order(ByteOrder.LITTLE_ENDIAN);
        dateBuf.putInt(2);
        dateBuf.putLong(1700000000000L);
        dateBuf.putLong(1700086400000L);
        List<Long> dates = SonyRemoteProtocol.parseCapturedDateList(dateBuf.array());
        assertEquals(2, dates.size());
        assertEquals(1700086400000L, (long) dates.get(1));

        // Build minimal 0x923C page with 1 content containing 1 .HIF file
        byte[] path = "/DCIM/100MSDCF/DSC09999.HIF\u0000".getBytes(StandardCharsets.UTF_8);
        ByteBuffer pageBuf = ByteBuffer.allocate(0x90 + 256 + path.length).order(ByteOrder.LITTLE_ENDIAN);
        pageBuf.position(0x90);
        pageBuf.putInt(1); // contentCount
        pageBuf.putInt(1); // type = still
        pageBuf.putInt(42); // contentId
        pageBuf.putInt(100); // dirNumber
        pageBuf.putInt(9999); // fileNumber
        pageBuf.putInt(0); // groupType
        pageBuf.putInt(0); // groupId
        pageBuf.putInt(1); // representative
        pageBuf.putLong(1735200000000L); // createdUtcMs
        pageBuf.putLong(1735200000000L); // modifiedUtcMs
        pageBuf.putLong(1735228800000L); // createdLocalMs
        pageBuf.putLong(1735228800000L); // modifiedLocalMs
        pageBuf.putInt(0); // rating
        pageBuf.putInt(0); // protected
        pageBuf.putInt(0); // reserved
        pageBuf.putInt(0); // shotMarkCount
        pageBuf.putInt(1); // fileCount
        pageBuf.putInt(2); // fileId
        pageBuf.putInt(path.length);
        pageBuf.put(path);
        pageBuf.putInt(0x3800); // formatCode (Undefined — must match .HIF by ext)
        pageBuf.putLong(26_000_000L); // sizeBytes
        pageBuf.position(pageBuf.position() + 32); // UMID
        pageBuf.putInt(1); // hasImageParams
        pageBuf.putInt(8640);
        pageBuf.putInt(5760);
        pageBuf.putInt(0); // hasVideoParams
        pageBuf.putInt(0); // hasAudioParams

        byte[] pageBytes = new byte[pageBuf.position()];
        pageBuf.flip();
        pageBuf.get(pageBytes);

        SonyRemoteProtocol.ContentsPage page = SonyRemoteProtocol.parseContentsInfoList(pageBytes, 1);
        assertEquals(1, page.contentCount);
        assertEquals(1, page.photos.size());
        CameraItem.Photo photo = page.photos.get(0);
        assertTrue(photo.isRemoteTransfer);
        assertEquals(1, photo.remoteSlot);
        assertEquals(42L, photo.remoteContentId);
        assertEquals(2, photo.remoteFileId);
        assertEquals(CameraItem.MediaKind.HEIF, photo.kind);
        assertEquals("DSC09999.HIF", photo.filename);
        assertEquals("DSC09999.heif", photo.exportFilename());
        assertEquals(8640, photo.width);
    }

    private static void putPtpString(ByteBuffer buf, String text) {
        buf.put((byte) (text.length() + 1));
        buf.put(text.getBytes(StandardCharsets.UTF_16LE));
        buf.putShort((short) 0);
    }
}
