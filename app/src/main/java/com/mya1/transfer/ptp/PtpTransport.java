package com.mya1.transfer.ptp;

import android.content.Context;
import android.hardware.usb.UsbConstants;
import android.hardware.usb.UsbDevice;
import android.hardware.usb.UsbDeviceConnection;
import android.hardware.usb.UsbEndpoint;
import android.hardware.usb.UsbInterface;
import android.hardware.usb.UsbManager;
import android.hardware.usb.UsbRequest;
import android.os.Build;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.concurrent.TimeoutException;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Android USB Host PTP/MTP + Sony PC Remote (RemoteTransfer 0x923B-0x923E) transport layer.
 *
 * - Supports BOTH Sony A1 「遥控拍摄 (PC Remote)」 AND 「图像传输 (MTP)」 modes seamlessly!
 * - In PC Remote mode: executes Sony SDIO handshake (0x9201/0x9202) and uses non-blocking
 *   RemoteTransfer (0x923B date list, 0x923C 100-item paginated list, 0x923E thumbnails/screennails,
 *   0x923D 4 MiB streaming download) without locking the camera shutter!
 * - Falls back cleanly to legacy SDIO contents transfer (0x9212) or standard MTP (0x1004-0x101B).
 * - Preserves ZENCHE's MIT-licensed sticky UsbRequest -> synchronous bulkTransfer fallback
 *   and endpoint halt recovery.
 */
public final class PtpTransport {

    public enum SessionMode {
        DISCONNECTED("未连接"),
        SONY_REMOTE_TRANSFER("遥控拍摄 · RemoteTransfer"),
        SONY_REMOTE_LEGACY("遥控拍摄 · SDIO"),
        STANDARD_MTP("MTP 图像传输");

        public final String label;

        SessionMode(String label) {
            this.label = label;
        }
    }

    public interface PermissionRequester {
        boolean ensureUsbPermission(UsbManager manager, UsbDevice device) throws Exception;
    }

    public interface TransferProgress {
        void onProgress(long bytesTransferred, long totalBytes);
    }

    public interface ScanProgress {
        void onScanProgress(int scannedObjects, int totalObjects);
    }

    public interface ConnectStatusListener {
        void onStatus(String message);
    }

    private static final int SONY_MODE_SELECT_PID = 0x096F;

    private static final int TYPE_COMMAND = 1;
    private static final int TYPE_DATA = 2;
    private static final int TYPE_RESPONSE = 3;

    private static final int RESPONSE_OK = 0x2001;
    private static final int RESPONSE_OPERATION_NOT_SUPPORTED = 0x2005;
    private static final int RESPONSE_STORE_NOT_AVAILABLE = 0x2013;
    private static final int RESPONSE_SESSION_ALREADY_OPEN = 0x201E;

    private static final int OP_OPEN_SESSION = 0x1002;
    private static final int OP_CLOSE_SESSION = 0x1003;
    private static final int OP_GET_STORAGE_IDS = 0x1004;
    private static final int OP_GET_STORAGE_INFO = 0x1005;
    private static final int OP_GET_OBJECT_HANDLES = 0x1007;
    private static final int OP_GET_OBJECT_INFO = 0x1008;
    private static final int OP_GET_OBJECT = 0x1009;
    private static final int OP_GET_THUMB = 0x100A;
    private static final int OP_GET_PARTIAL_OBJECT = 0x101B;

    private static final int USB_REQUEST_CLEAR_FEATURE = 0x01;
    private static final int USB_FEATURE_ENDPOINT_HALT = 0x00;
    private static final int USB_RECIPIENT_INTERFACE = 0x01;
    private static final int USB_RECIPIENT_ENDPOINT = 0x02;
    private static final int PTP_USB_REQUEST_RESET = 0x66;
    private static final int CONNECT_ATTEMPTS = 3;

    private static final int USB_BULK_CHUNK_BYTES =
            Build.VERSION.SDK_INT >= Build.VERSION_CODES.P ? 256 * 1024 : 16 * 1024;
    private static final int USB_LIVE_SINGLE_URB_BYTES =
            Build.VERSION.SDK_INT >= Build.VERSION_CODES.P ? 600 * 1024 : 16 * 1024;
    private static final int PIPELINE_DEPTH = 4; // 4 x 256 KiB = 1 MiB in-flight USB 3.2 DMA
    private static final int REMOTE_CHUNK_DEFAULT_BYTES = 16 * 1024 * 1024; // 16 MiB chunks for Sony 0x923D
    private static final int PARTIAL_CHUNK_DEFAULT_BYTES = 4 * 1024 * 1024; // 4 MiB chunks for MTP 0x101B
    private static final int PARTIAL_CHUNK_FALLBACK_BYTES = 1024 * 1024;    // 1 MiB fallback
    private static final int REMOTE_PAGE_LIMIT = 100;

    private final Context appContext;
    private final DiagnosticLog log;

    private final Object closeLock = new Object();
    private volatile UsbManager usbManager;
    private volatile UsbDevice connectedDevice;
    private volatile SonyCameraProfiles.Profile profile;
    private volatile UsbDeviceConnection connection;
    private volatile UsbInterface cameraInterface;
    private volatile UsbEndpoint bulkIn;
    private volatile UsbEndpoint bulkOut;
    private volatile boolean syncTransport;
    private volatile int maxSingleUrbBytes = USB_LIVE_SINGLE_URB_BYTES;
    private UsbRequest cachedInRequest;
    private UsbDeviceConnection cachedInConn;
    private UsbEndpoint cachedInEp;
    private UsbRequest cachedOutRequest;
    private UsbDeviceConnection cachedOutConn;
    private UsbEndpoint cachedOutEp;
    private boolean partialObjectSupported = true;
    private volatile SessionMode sessionMode = SessionMode.DISCONNECTED;
    private int transactionId = 0;

    // Reusable direct buffers for UsbRequest reads (600 KiB fits full Turbo L0 640x426 in 1 URB!)
    private final ByteBuffer reusableDirectBuffer = ByteBuffer.allocateDirect(USB_LIVE_SINGLE_URB_BYTES);
    private final ByteBuffer[] pipelineBuffers = createPipelineBuffers();
    private final byte[] reusableTransferArray = new byte[USB_BULK_CHUNK_BYTES];

    private static ByteBuffer[] createPipelineBuffers() {
        ByteBuffer[] arr = new ByteBuffer[PIPELINE_DEPTH];
        for (int i = 0; i < PIPELINE_DEPTH; i++) {
            arr[i] = ByteBuffer.allocateDirect(USB_BULK_CHUNK_BYTES);
        }
        return arr;
    }

    public PtpTransport(Context context, DiagnosticLog log) {
        this.appContext = context.getApplicationContext();
        this.log = log;
    }

    public boolean isConnected() {
        return connection != null;
    }

    public boolean matchesConnectedDevice(UsbDevice device) {
        UsbDevice active = connectedDevice;
        if (active == null) return false;
        if (device == null) return true;
        return active.getDeviceId() == device.getDeviceId()
                || (active.getVendorId() == device.getVendorId()
                && active.getProductId() == device.getProductId());
    }

    public SessionMode getSessionMode() {
        return sessionMode;
    }

    public synchronized String getCameraName() {
        return profile != null ? profile.displayName : "未连接";
    }

    public synchronized String getDeviceId() {
        if (connectedDevice == null) return "none";
        return String.format(
                Locale.US,
                "%04x_%04x",
                connectedDevice.getVendorId(),
                connectedDevice.getProductId());
    }

    public synchronized String getTransportSummary() {
        if (connection == null) return "未连接";
        String link = syncTransport ? "Sync Bulk" : "USB Async";
        return sessionMode.label + " · " + link;
    }

    public synchronized String getShortModeLabel() {
        switch (sessionMode) {
            case SONY_REMOTE_TRANSFER:
            case SONY_REMOTE_LEGACY:
                return "遥控拍摄";
            case STANDARD_MTP:
                return "MTP";
            default:
                return "未连接";
        }
    }

    public synchronized String getShortBadgeLabel() {
        switch (sessionMode) {
            case SONY_REMOTE_TRANSFER:
                return syncTransport ? "Remote · Sync" : "RemoteTransfer";
            case SONY_REMOTE_LEGACY:
                return "SDIO";
            case STANDARD_MTP:
                return syncTransport ? "MTP · Sync" : "MTP";
            default:
                return "未连接";
        }
    }

    public boolean hasReadyCameraDevice() {
        UsbManager manager = (UsbManager) appContext.getSystemService(Context.USB_SERVICE);
        return manager != null && findCameraDevice(manager) != null;
    }

    public boolean isWaitingForSonyModeSelect() {
        UsbManager manager = (UsbManager) appContext.getSystemService(Context.USB_SERVICE);
        return manager != null && findCameraDevice(manager) == null && hasSonyModeSelectionPrompt(manager);
    }

    public synchronized SonyCameraProfiles.Profile connect(
            PermissionRequester permissionRequester) throws Exception {
        return connect(permissionRequester, null);
    }

    public synchronized SonyCameraProfiles.Profile connect(
            PermissionRequester permissionRequester,
            ConnectStatusListener statusListener) throws Exception {
        forceDisconnect(null);
        UsbManager manager = (UsbManager) appContext.getSystemService(Context.USB_SERVICE);
        if (manager == null) {
            throw new Exception("当前设备不支持 Android USB Host 模式。");
        }

        UsbDevice selected = waitForReadyCamera(manager, statusListener);
        if (selected == null) {
            if (hasSonyModeSelectionPrompt(manager)) {
                throw new Exception(
                        "等待选择 USB 模式超时：请在 A1 屏幕上选择「遥控拍摄 (PC Remote)」或「图像传输 (MTP)」，选好后将自动连接。");
            }
            throw new Exception(
                    "未检测到 USB 相机。请用 Type-C 线直连 Sony A1 并选择「遥控拍摄」或「图像传输 (MTP)」。");
        }

        SonyCameraProfiles.Profile resolved = SonyCameraProfiles.resolve(selected);
        if (!manager.hasPermission(selected)
                && !permissionRequester.ensureUsbPermission(manager, selected)) {
            throw new Exception("未获得 " + resolved.displayName + " 的 USB 访问权限。");
        }

        usbManager = manager;
        connectedDevice = selected;
        profile = resolved;
        partialObjectSupported = true;
        sessionMode = SessionMode.STANDARD_MTP;

        try {
            openFreshTransport(selected, permissionRequester);
            openSessionWithRecovery(permissionRequester);
            negotiateCameraMode();
        } catch (Exception error) {
            closeTransport();
            throw error;
        }
        return resolved;
    }

    /**
     * Patiently waits for Sony A1 to transition from USB mode-select (0x096F) to PC Remote (0x0D1C)
     * or MTP (0x0D1B) so users never fail just because they tapped the camera screen a bit slowly!
     */
    private UsbDevice waitForReadyCamera(
            UsbManager manager,
            ConnectStatusListener statusListener) throws InterruptedException {
        UsbDevice selected = findCameraDevice(manager);
        if (selected != null) return selected;

        boolean sawModePrompt = hasSonyModeSelectionPrompt(manager);
        long now = System.currentTimeMillis();
        // Give up to 35 seconds when user is choosing USB mode on A1; 3.5 seconds if mid-transition
        long deadline = now + (sawModePrompt ? 35_000L : 3_500L);
        long promptLostAt = -1L;
        String lastStatus = null;

        while (System.currentTimeMillis() < deadline) {
            selected = findCameraDevice(manager);
            if (selected != null) {
                if (sawModePrompt || promptLostAt > 0) {
                    // Brief settle delay after Sony A1 finishes re-enumerating 0x096F -> 0x0D1C/0x0D1B
                    Thread.sleep(280);
                }
                return selected;
            }
            boolean promptNow = hasSonyModeSelectionPrompt(manager);
            if (promptNow) {
                sawModePrompt = true;
                promptLostAt = -1L;
                String msg = "已检测到 Sony A1，请在相机上选择「遥控拍摄」或「图像传输」（自动等待连接…）";
                if (!msg.equals(lastStatus)) {
                    lastStatus = msg;
                    if (statusListener != null) statusListener.onStatus(msg);
                }
            } else if (sawModePrompt) {
                // 0x096F just vanished: user either picked a mode (A1 takes 1.5-4s to re-enumerate) or unplugged
                if (promptLostAt < 0) {
                    promptLostAt = System.currentTimeMillis();
                    deadline = Math.min(deadline, promptLostAt + 8_000L);
                    String msg = "相机正在切换 USB 模式，自动连接中…";
                    if (!msg.equals(lastStatus)) {
                        lastStatus = msg;
                        if (statusListener != null) statusListener.onStatus(msg);
                    }
                }
            }
            Thread.sleep(250);
        }
        return findCameraDevice(manager);
    }

    /**
     * Probes GetDeviceInfo (0x1001) to detect whether the camera is in Sony PC Remote mode
     * (supporting 0x923B-0x923E RemoteTransfer or 0x9212 legacy contents transfer) vs MTP mode.
     */
    private void negotiateCameraMode() {
        SonyRemoteProtocol.DeviceInfo devInfo = null;
        try {
            byte[] rawInfo = transactToBytes(SonyRemoteProtocol.OP_GET_DEVICE_INFO, null, 10_000);
            devInfo = SonyRemoteProtocol.parseDeviceInfo(rawInfo);
            log.info("usb", String.format(
                    Locale.US,
                    "DeviceInfo model=%s ops=%d sdio=%s remoteTransfer=%s legacyCT=%s",
                    devInfo.model,
                    devInfo.operations.size(),
                    devInfo.supportsSonySdio(),
                    devInfo.supportsRemoteTransfer(),
                    devInfo.supportsLegacyContentsTransfer()));
        } catch (Exception err) {
            log.warn("usb", "GetDeviceInfo 探测失败，默认走标准 MTP：" + err.getMessage());
        }

        if (devInfo != null && devInfo.supportsRemoteTransfer()) {
            performSonySdioHandshake();
            sessionMode = SessionMode.SONY_REMOTE_TRANSFER;
            log.info("usb", "已启用 Sony 遥控拍摄模式 (RemoteTransfer 0x923B-0x923E，不锁机身)");
            return;
        }

        if (devInfo != null && devInfo.supportsSonySdio()) {
            // Check if GetStorageIDs works directly (MTP) or returns StoreNotAvailable (PC Remote)
            boolean storageReady = false;
            try {
                byte[] ids = transactToBytes(OP_GET_STORAGE_IDS, null, 8_000);
                storageReady = !CameraStorageParser.parseU32Array(ids).isEmpty();
            } catch (Exception ignored) {
            }
            if (!storageReady) {
                performSonySdioHandshake();
                // Re-probe RemoteTransfer in case 0x923B only activates after SDIO handshake
                if (probeRemoteTransferAfterHandshake()) {
                    sessionMode = SessionMode.SONY_REMOTE_TRANSFER;
                    log.info("usb", "SDIO 握手后已启用 Sony RemoteTransfer (0x923B-0x923E)");
                    return;
                }
                if (devInfo.supportsLegacyContentsTransfer()) {
                    enterLegacyContentsTransferMode();
                    sessionMode = SessionMode.SONY_REMOTE_LEGACY;
                    log.info("usb", "已通过 SDIO 0x9212 进入内容传输模式");
                    return;
                }
            }
        }

        sessionMode = SessionMode.STANDARD_MTP;
        log.info("usb", "当前模式：标准 USB MTP 图像传输");
    }

    private void performSonySdioHandshake() {
        try {
            transactToBytes(SonyRemoteProtocol.OP_SDIO_CONNECT, new long[]{1, 0, 0}, 8_000);
        } catch (Exception err) {
            log.warn("sdio", "SDIO_Connect(1) 返回：" + err.getMessage());
        }
        try {
            transactToBytes(SonyRemoteProtocol.OP_SDIO_CONNECT, new long[]{2, 0, 0}, 8_000);
        } catch (Exception err) {
            log.warn("sdio", "SDIO_Connect(2) 返回：" + err.getMessage());
        }
        try {
            transactToBytes(
                    SonyRemoteProtocol.OP_SDIO_GET_EXT_DEVICE_INFO,
                    new long[]{SonyRemoteProtocol.SDIO_PROTOCOL_V3},
                    8_000);
        } catch (Exception v3Err) {
            try {
                transactToBytes(
                        SonyRemoteProtocol.OP_SDIO_GET_EXT_DEVICE_INFO,
                        new long[]{SonyRemoteProtocol.SDIO_PROTOCOL_V2},
                        8_000);
            } catch (Exception v2Err) {
                log.warn("sdio", "SDIO_GetExtDeviceInfo 返回：" + v2Err.getMessage());
            }
        }
        try {
            transactToBytes(SonyRemoteProtocol.OP_SDIO_CONNECT, new long[]{3, 0, 0}, 8_000);
        } catch (Exception err) {
            log.warn("sdio", "SDIO_Connect(3) 返回：" + err.getMessage());
        }
    }

    private boolean probeRemoteTransferAfterHandshake() {
        try {
            transactToBytes(SonyRemoteProtocol.OP_REMOTE_GET_DATE_LIST, new long[]{1}, 6_000);
            return true;
        } catch (Exception ignored) {
            return false;
        }
    }

    private void enterLegacyContentsTransferMode() {
        boolean ok = false;
        try {
            transactToBytes(SonyRemoteProtocol.OP_SDIO_SET_CONTENTS_TRANSFER_MODE, new long[]{2, 1, 0}, 8_000);
            ok = true;
        } catch (Exception ignored) {
        }
        if (!ok) {
            try {
                transactToBytes(SonyRemoteProtocol.OP_SDIO_SET_CONTENTS_TRANSFER_MODE, new long[]{1, 1, 0}, 8_000);
            } catch (Exception err) {
                log.warn("sdio", "0x9212 切换内容传输模式失败：" + err.getMessage());
            }
        }
    }

    public synchronized void disconnect() {
        positionRate.reset();
        if (connection != null) {
            try {
                transactToBytes(OP_CLOSE_SESSION, null, 1_200);
            } catch (Exception ignored) {
            }
        }
        closeTransport();
    }

    /**
     * Immediate, NON-BLOCKING software USB teardown for physical cable detach.
     * Never waits for the synchronized PTP lock and never sends OP_CLOSE_SESSION to a dead cable;
     * closing the UsbDeviceConnection immediately unblocks any stuck bulkTransfer/requestWait
     * so re-plugging the Sony A1 reconnects cleanly on the first attempt!
     */
    public void forceDisconnect(String reason) {
        UsbDeviceConnection conn;
        UsbInterface iface;
        UsbRequest inReq;
        UsbRequest outReq;
        boolean hadActive;
        synchronized (closeLock) {
            conn = connection;
            iface = cameraInterface;
            inReq = cachedInRequest;
            outReq = cachedOutRequest;
            cachedInRequest = null;
            cachedInConn = null;
            cachedInEp = null;
            cachedOutRequest = null;
            cachedOutConn = null;
            cachedOutEp = null;
            maxSingleUrbBytes = USB_LIVE_SINGLE_URB_BYTES;
            hadActive = (conn != null || connectedDevice != null || sessionMode != SessionMode.DISCONNECTED);
            connection = null;
            cameraInterface = null;
            bulkIn = null;
            bulkOut = null;
            usbManager = null;
            connectedDevice = null;
            profile = null;
            syncTransport = false;
            sessionMode = SessionMode.DISCONNECTED;
            transactionId = 0;
        }
        closeQuietRequest(inReq);
        closeQuietRequest(outReq);
        if (conn != null) {
            if (iface != null) {
                try {
                    conn.releaseInterface(iface);
                } catch (RuntimeException ignored) {
                }
            }
            try {
                conn.close();
            } catch (RuntimeException ignored) {
            }
        }
        if (hadActive && reason != null && !reason.isEmpty()) {
            log.info("usb", reason);
        }
    }

    public synchronized CameraItem.Snapshot scanStorage(ScanProgress progress) throws Exception {
        ensureConnected();
        if (sessionMode == SessionMode.SONY_REMOTE_TRANSFER) {
            return scanViaSonyRemoteTransfer(progress);
        }
        return scanViaStandardMtp(progress);
    }

    /**
     * Ultra-fast Sony PC RemoteTransfer scan (0x923B date list + 0x923C paginated 100-item pages).
     * Scans both Slot 1 and Slot 2 on Sony A1 without locking the shutter!
     */
    private CameraItem.Snapshot scanViaSonyRemoteTransfer(ScanProgress progress) throws Exception {
        long startMs = System.currentTimeMillis();
        List<CameraItem.Volume> volumes = new ArrayList<>();
        List<CameraItem.Photo> allPhotos = new ArrayList<>();
        Set<Long> seenHandles = new HashSet<>();

        for (int slot = 1; slot <= 2; slot++) {
            List<Long> dates;
            try {
                byte[] dateRaw = transactToBytes(
                        SonyRemoteProtocol.OP_REMOTE_GET_DATE_LIST,
                        new long[]{slot},
                        10_000);
                dates = SonyRemoteProtocol.parseCapturedDateList(dateRaw);
            } catch (Exception err) {
                if (!isConnected()) throw err;
                if (slot == 1) {
                    log.warn("remote", "卡槽 1 读取日期列表失败：" + err.getMessage());
                }
                continue;
            }
            if (dates.isEmpty()) continue;

            volumes.add(new CameraItem.Volume(
                    (((long) slot) << 16) | 0x0001L,
                    "卡槽 " + slot,
                    0L, 0L, 0L, false));

            // Walk pages starting from timestamp 0 (oldest->newest cursor) in batches of 100
            long cursorUtcMs = 0L;
            int slotPhotosBefore = allPhotos.size();
            int safetyPages = 0;
            while (safetyPages++ < 500) {
                long afterLo = cursorUtcMs & 0xFFFFFFFFL;
                long afterHi = (cursorUtcMs >>> 32) & 0xFFFFFFFFL;
                byte[] pageRaw;
                try {
                    pageRaw = transactToBytes(
                            SonyRemoteProtocol.OP_REMOTE_GET_CONTENTS_LIST,
                            new long[]{afterLo, afterHi, REMOTE_PAGE_LIMIT, slot, 0},
                            15_000);
                } catch (PtpResponseException ptpErr) {
                    log.warn("remote", "卡槽 " + slot + " 分页结束/错误：" + ptpErr.getMessage());
                    break;
                }
                SonyRemoteProtocol.ContentsPage page =
                        SonyRemoteProtocol.parseContentsInfoList(pageRaw, slot);
                int addedThisPage = 0;
                for (CameraItem.Photo photo : page.photos) {
                    if (seenHandles.add(photo.handle)) {
                        allPhotos.add(photo);
                        addedThisPage++;
                    }
                }
                if (progress != null) {
                    progress.onScanProgress(allPhotos.size(), 0);
                }
                if (page.contentCount < REMOTE_PAGE_LIMIT) {
                    break;
                }
                if (page.lastCreatedUtcMs > cursorUtcMs) {
                    cursorUtcMs = page.lastCreatedUtcMs;
                } else if (addedThisPage > 0) {
                    // Burst with >100 shots sharing the exact same second: nudge cursor forward
                    cursorUtcMs = cursorUtcMs + 1000L;
                } else {
                    break;
                }
            }
            log.info("remote", "卡槽 " + slot + " 扫描完成："
                    + (allPhotos.size() - slotPhotosBefore) + " 张照片（"
                    + safetyPages + " 页，" + dates.size() + " 个拍摄日）");
        }

        allPhotos.sort((a, b) -> {
            int cmp = Long.compare(b.capturedAtEpochMs, a.capturedAtEpochMs);
            if (cmp != 0) return cmp;
            return b.filename.compareToIgnoreCase(a.filename);
        });

        long elapsed = System.currentTimeMillis() - startMs;
        log.info("storage", String.format(
                Locale.US,
                "%s 遥控拍摄扫描完成：%d 个卡槽，%d 张照片，耗时 %.2fs",
                getCameraName(), volumes.size(), allPhotos.size(), elapsed / 1000.0));
        return new CameraItem.Snapshot(getDeviceId(), getCameraName(), volumes, allPhotos);
    }

    private CameraItem.Snapshot scanViaStandardMtp(ScanProgress progress) throws Exception {
        long startMs = System.currentTimeMillis();
        List<CameraItem.Volume> volumes = new ArrayList<>();
        List<CameraItem.Photo> photos = new ArrayList<>();

        List<Long> storageIds = pollStorageIds();
        if (storageIds.isEmpty()) {
            throw new Exception("未读取到相机存储卡，请确认已插入存储卡并开启 MTP 或遥控拍摄模式。");
        }

        for (long storageId : storageIds) {
            byte[] storageInfoData = transactToBytes(
                    OP_GET_STORAGE_INFO, new long[]{storageId}, 15_000);
            volumes.add(CameraStorageParser.parseStorageInfo(storageId, storageInfoData));
            collectMtpStoragePhotos(storageId, photos, progress);
        }

        photos.sort((a, b) -> {
            int cmp = Long.compare(b.capturedAtEpochMs, a.capturedAtEpochMs);
            if (cmp != 0) return cmp;
            int byDateStr = b.capturedAtDisplay.compareTo(a.capturedAtDisplay);
            if (byDateStr != 0) return byDateStr;
            return b.filename.compareToIgnoreCase(a.filename);
        });

        long elapsed = System.currentTimeMillis() - startMs;
        log.info("storage", String.format(
                Locale.US,
                "%s MTP 扫描完成：%d 个存储卡，%d 张照片，耗时 %.2fs",
                getCameraName(), volumes.size(), photos.size(), elapsed / 1000.0));
        return new CameraItem.Snapshot(getDeviceId(), getCameraName(), volumes, photos);
    }

    private List<Long> pollStorageIds() throws Exception {
        Exception lastErr = null;
        for (int attempt = 0; attempt < 5; attempt++) {
            if (attempt > 0) Thread.sleep(250);
            try {
                byte[] data = transactToBytes(OP_GET_STORAGE_IDS, null, 15_000);
                List<Long> ids = CameraStorageParser.parseU32Array(data);
                if (!ids.isEmpty()) return ids;
            } catch (Exception err) {
                lastErr = err;
            }
        }
        if (lastErr != null) throw lastErr;
        return Collections.emptyList();
    }

    private void collectMtpStoragePhotos(
            long storageId,
            List<CameraItem.Photo> outPhotos,
            ScanProgress progress) throws Exception {
        List<Long> flatHandles = null;
        try {
            byte[] allData = transactToBytes(
                    OP_GET_OBJECT_HANDLES,
                    new long[]{storageId, 0, 0},
                    30_000);
            flatHandles = CameraStorageParser.parseU32Array(allData);
        } catch (Exception error) {
            log.warn("storage", "平铺枚举句柄失败，回退目录递归：" + error.getMessage());
        }

        if (flatHandles != null && !flatHandles.isEmpty()) {
            int total = flatHandles.size();
            int scanned = 0;
            for (int i = total - 1; i >= 0; i--) {
                long handle = flatHandles.get(i);
                scanned++;
                if (progress != null && (scanned % 25 == 0 || scanned == total)) {
                    progress.onScanProgress(scanned, total);
                }
                try {
                    byte[] info = transactToBytes(OP_GET_OBJECT_INFO, new long[]{handle}, 15_000);
                    if (CameraStorageParser.isAssociation(info)) continue;
                    CameraItem.Photo photo = CameraStorageParser.parseObjectInfo(handle, info);
                    if (photo != null) {
                        outPhotos.add(photo);
                    }
                } catch (Exception itemErr) {
                    log.warn("storage", "跳过异常对象句柄 0x" + Long.toHexString(handle)
                            + ": " + itemErr.getMessage());
                }
            }
            return;
        }

        ArrayDeque<Long> pending = new ArrayDeque<>(
                CameraStorageParser.parseU32Array(transactToBytes(
                        OP_GET_OBJECT_HANDLES,
                        new long[]{storageId, 0, 0xFFFFFFFFL},
                        30_000)));
        Set<Long> visited = new HashSet<>();
        int scanned = 0;
        while (!pending.isEmpty()) {
            long handle = pending.removeFirst();
            if (!visited.add(handle)) continue;
            scanned++;
            if (progress != null && scanned % 20 == 0) {
                progress.onScanProgress(scanned, scanned + pending.size());
            }
            byte[] info = transactToBytes(OP_GET_OBJECT_INFO, new long[]{handle}, 15_000);
            if (CameraStorageParser.isAssociation(info)) {
                List<Long> children = CameraStorageParser.parseU32Array(transactToBytes(
                        OP_GET_OBJECT_HANDLES,
                        new long[]{storageId, 0, handle},
                        30_000));
                for (long child : children) {
                    if (!visited.contains(child)) pending.addLast(child);
                }
                continue;
            }
            CameraItem.Photo photo = CameraStorageParser.parseObjectInfo(handle, info);
            if (photo != null) {
                outPhotos.add(photo);
            }
        }
    }

    /** Fetch embedded JPEG thumbnail for either Sony RemoteTransfer (0x923E) or MTP (0x100A). */
    public synchronized byte[] getThumbnail(CameraItem.Photo photo) throws Exception {
        ensureConnected();
        if (photo.isRemoteTransfer) {
            return transactToBytes(
                    SonyRemoteProtocol.OP_REMOTE_GET_COMPRESSED_DATA,
                    new long[]{photo.remoteContentId, photo.remoteFileParam(), 1L},
                    20_000);
        }
        return transactToBytes(OP_GET_THUMB, new long[]{photo.handle}, 25_000);
    }

    /**
     * Fetch high-res embedded JPEG screennail (1616x1080) when in Sony RemoteTransfer mode,
     * falling back to standard thumbnail otherwise. Great for instant RAW / 4:2:2 HEIF previews!
     */
    public synchronized byte[] getScreennailOrThumb(CameraItem.Photo photo) throws Exception {
        ensureConnected();
        if (photo.isRemoteTransfer) {
            try {
                byte[] screen = transactToBytes(
                        SonyRemoteProtocol.OP_REMOTE_GET_COMPRESSED_DATA,
                        new long[]{photo.remoteContentId, photo.remoteFileParam(), 2L},
                        20_000);
                if (screen != null && screen.length > 0) return screen;
            } catch (Exception ignored) {
            }
        }
        return getThumbnail(photo);
    }

    /** Fetch a Live View JPEG frame in Sony PC Remote mode (handle 0xFFFFC002). */
    public byte[] fetchLiveViewFrame() throws Exception {
        var jpeg = fetchLiveViewFrame(new LiveViewBuffer());
        return jpeg == null ? null : Arrays.copyOfRange(jpeg.data(),jpeg.offset(),jpeg.offset()+jpeg.length());
    }

    /** Returns a borrowed slice. Do not write to target until the decoder has finished. */
    public synchronized SonyRemoteControl.JpegSlice fetchLiveViewFrame(LiveViewBuffer target) throws Exception {
        return fetchLiveViewFrame(target, 6000);
    }

    public synchronized SonyRemoteControl.JpegSlice fetchLiveViewFrame(LiveViewBuffer target, int timeoutMs) throws Exception {
        ensureConnected();
        if (sessionMode != SessionMode.SONY_REMOTE_TRANSFER
                && sessionMode != SessionMode.SONY_REMOTE_LEGACY) {
            throw new Exception("实时取景需要在 Sony「遥控拍摄 (PC Remote)」模式下使用。");
        }
        target.reset();
        transactToStream(OP_GET_OBJECT, new long[]{SonyRemoteControl.LIVE_VIEW_HANDLE},
                null, target, null, null, timeoutMs);
        return target.jpeg();
    }

    /**
     * Probes ILCE-1 4.00 A1PLUGIN.SO pure-RAM PTP Turbo Bridge (opcode 0x92F0, mode=0).
     * Returns null cleanly on stock unmodded cameras (0x2005 Operation Not Supported).
     */
    public synchronized TurboBridgeProtocol.FrameHeader probeTurboBridge() {
        if (!supportsLiveViewRemote()) return null;
        try {
            byte[] raw = transactToBytes(
                    TurboBridgeProtocol.OP_GET_HMONI,
                    new long[]{TurboBridgeProtocol.MODE_PROBE, 0L},
                    400);
            TurboBridgeProtocol.FrameHeader hdr =
                    TurboBridgeProtocol.parseHeader(raw, 0, raw != null ? raw.length : 0);
            android.util.Log.i("MyA1-Turbo", String.format(Locale.US,
                    "probe 0x92F0 len=%d hdr=%s", raw != null ? raw.length : -1, String.valueOf(hdr)));
            return hdr;
        } catch (Exception err) {
            android.util.Log.i("MyA1-Turbo", "probe 0x92F0 failed: " + err.getMessage());
            clearEndpointHalt(bulkIn);
            return null;
        }
    }

    public int getMaxSingleUrbKb() {
        return maxSingleUrbBytes / 1024;
    }

    /**
     * Fetches a live 60/90/120 Hz H_MONI UYVY frame (L1 320x213 or L0 640x426) via 0x92F0.
     * Passing lastSeq > 0 paces camera delivery to the next brand-new sensor VSync.
     */
    public synchronized TurboBridgeProtocol.FrameSlice fetchTurboHMoniFrame(
            LiveViewBuffer target, int mode, int lastSeq, int timeoutMs) throws Exception {
        return fetchTurboHMoniFrame(
                target,
                new long[]{mode & 0xFFFFFFFFL, lastSeq & 0xFFFFFFFFL},
                timeoutMs);
    }

    /**
     * Fetches a live H_MONI frame with arbitrary 0x92F0 command params (supports SKIP_DUP +
     * zero-overhead piggybacked AF in params[2..4]).
     */
    public synchronized TurboBridgeProtocol.FrameSlice fetchTurboHMoniFrame(
            LiveViewBuffer target, long[] params, int timeoutMs) throws Exception {
        ensureConnected();
        if (!supportsLiveViewRemote()) {
            throw new Exception("Turbo 取景需要在 Sony「遥控拍摄 (PC Remote)」模式下使用。");
        }
        target.reset();
        transactToStream(
                TurboBridgeProtocol.OP_GET_HMONI,
                params,
                null, target, null, null, timeoutMs);
        return target.turboFrame();
    }

    /**
     * Sends a 64-byte AF proposal directly into CP Page 1 (H2-H6 Wide/Zone/Spot + H8-H9 120 Hz RT)
     * via opcode 0x92F1 and returns live hardware ACK counters.
     */
    public synchronized TurboBridgeProtocol.AfAck sendTurboAfProposal(byte[] payload64) throws Exception {
        ensureConnected();
        int[] respParams = transactWithDataParams(TurboBridgeProtocol.OP_SET_AF, null, payload64, 1_500);
        int applied = respParams.length >= 1 ? respParams[0] : 0;
        int diag = respParams.length >= 2 ? respParams[1] : 0;
        return new TurboBridgeProtocol.AfAck(applied, diag);
    }

    /** Reads Sony extended camera properties (Aperture, Shutter, ISO, EV, Focus, Battery, Rec). */
    public synchronized SonyRemoteControl.CameraHud fetchCameraHud() throws Exception {
        ensureConnected();
        byte[] raw = transactToBytes(SonyRemoteControl.OP_GET_ALL_EXT_PROPS, null, 8_000);
        return SonyRemoteControl.parseAllExtProps(raw);
    }

    /** Writes a Sony extended property via 0x9205 (e.g., Aperture, Shutter, ISO, EV, Focus). */
    public synchronized void setCameraExtProp(int propCode, int dataType, long value) throws Exception {
        ensureConnected();
        byte[] payload = SonyRemoteControl.encodeTypedValue(dataType, value);
        transactWithData(SonyRemoteControl.OP_SET_EXT_PROP, new long[]{propCode}, payload, 8_000);
        log.info("remote", String.format(
                Locale.US, "设置相机参数 0x%04X = %s",
                propCode, SonyRemoteControl.formatPropValue(propCode, value)));
    }

    /** Triggers AF half-press (S1) + Shutter release (S2) on Sony A1 via 0x9207. */
    public synchronized void triggerShutterCapture() throws Exception {
        ensureConnected();
        byte[] press = SonyRemoteControl.encodeTypedValue(SonyRemoteControl.DTC_UINT16, 2L);
        byte[] release = SonyRemoteControl.encodeTypedValue(SonyRemoteControl.DTC_UINT16, 1L);
        try {
            transactWithData(SonyRemoteControl.OP_CONTROL_DEVICE, new long[]{SonyRemoteControl.CTRL_SHUTTER_S1}, press, 5_000);
            Thread.sleep(220);
            transactWithData(SonyRemoteControl.OP_CONTROL_DEVICE, new long[]{SonyRemoteControl.CTRL_SHUTTER_S2}, press, 5_000);
            Thread.sleep(100);
        } finally {
            try {
                transactWithData(SonyRemoteControl.OP_CONTROL_DEVICE, new long[]{SonyRemoteControl.CTRL_SHUTTER_S2}, release, 3_000);
            } catch (Exception ignored) {
            }
            try {
                transactWithData(SonyRemoteControl.OP_CONTROL_DEVICE, new long[]{SonyRemoteControl.CTRL_SHUTTER_S1}, release, 3_000);
            } catch (Exception ignored) {
            }
        }
        log.info("remote", "已触发遥控快门拍摄 (S1+S2)");
    }

    /** S1 only. This never issues the S2 shutter command. */
    public synchronized void setTrackingHalfPress(boolean pressed) throws Exception {
        ensureConnected();
        byte[] value = SonyRemoteControl.encodeTypedValue(SonyRemoteControl.DTC_UINT16, pressed ? 2L : 1L);
        transactWithData(SonyRemoteControl.OP_CONTROL_DEVICE,
                new long[]{SonyRemoteControl.CTRL_SHUTTER_S1}, value, 1200);
        log.info("remote", pressed ? "AI 跟随 · S1 持续半按" : "AI 跟随 · S1 已释放");
    }

    /** Called synchronously on the PTP owner thread between S1 press and release. */
    public interface AfHold {
        void hold(int millis) throws InterruptedException;
    }

    public synchronized void triggerAutofocusPulse() throws Exception {
        triggerAutofocusPulse(Thread::sleep);
    }

    public synchronized void triggerAutofocusPulse(AfHold hold) throws Exception {
        ensureConnected();
        byte[] press = SonyRemoteControl.encodeTypedValue(SonyRemoteControl.DTC_UINT16, 2L);
        byte[] release = SonyRemoteControl.encodeTypedValue(SonyRemoteControl.DTC_UINT16, 1L);
        try {
            transactWithData(SonyRemoteControl.OP_CONTROL_DEVICE, new long[]{SonyRemoteControl.CTRL_SHUTTER_S1}, press, 5_000);
            hold.hold(380);
        } finally {
            try {
                transactWithData(SonyRemoteControl.OP_CONTROL_DEVICE, new long[]{SonyRemoteControl.CTRL_SHUTTER_S1}, release, 3_000);
            } catch (Exception ignored) {
            }
        }
        log.info("remote", "已触发半按对焦 (AF-ON)");
    }

    /** Toggles movie recording start/stop via 0x9207 (0xD2C8). */
    public synchronized void toggleMovieRecording() throws Exception {
        ensureConnected();
        byte[] press = SonyRemoteControl.encodeTypedValue(SonyRemoteControl.DTC_UINT16, 2L);
        byte[] release = SonyRemoteControl.encodeTypedValue(SonyRemoteControl.DTC_UINT16, 1L);
        try {
            transactWithData(SonyRemoteControl.OP_CONTROL_DEVICE, new long[]{SonyRemoteControl.CTRL_MOVIE_RECORD}, press, 5_000);
            Thread.sleep(100);
        } finally {
            try {
                transactWithData(SonyRemoteControl.OP_CONTROL_DEVICE, new long[]{SonyRemoteControl.CTRL_MOVIE_RECORD}, release, 3_000);
            } catch (Exception ignored) {
            }
        }
        log.info("remote", "已切换录像启停");
    }

    /**
     * Moves AF point / triggers Touch AF at normalized (0..1, 0..1) viewfinder coordinates.
     *
     * Sony A1 PC Remote expects Touch AF via SDIO_ControlDeviceB (0x9207), NOT 0x9205!
     * - 0xD2DC (AFAreaPosition) moves Spot / Expanded Spot AF frame.
     * - 0xD2E4 (RemoteTouch) triggers Touch Focus / Touch Tracking in Wide or Tracking modes.
     */
    public synchronized long setTouchFocusPoint(float normX, float normY, long activeFocusArea) throws Exception {
        ensureConnected();
        long packed = SonyRemoteControl.packTouchCoordinates(normX, normY);
        byte[] payload = SonyRemoteControl.encodeTypedValue(SonyRemoteControl.DTC_UINT32, packed);
        int x = (int) ((packed >>> 16) & 0xFFFFL);
        int y = (int) (packed & 0xFFFFL);

        int control = SonyRemoteControl.touchControl(activeFocusArea);
        long start = System.nanoTime();
        transactWithData(SonyRemoteControl.OP_CONTROL_DEVICE, new long[]{control}, payload, 5_000);
        long ack = System.nanoTime();
        String rate = control == SonyRemoteControl.CTRL_AF_AREA_POSITION
                ? " · 近 1 秒移点确认 " + positionRate.acknowledge(ack) + " 次" : "";
        log.info("remote", String.format(Locale.US, "Touch AF 0x%04X area=0x%X (%d,%d) · PTP %.2f ms%s",
                control, activeFocusArea, x, y, (ack-start)/1e6, rate));
        return ack;
    }

    private final FocusRate positionRate = new FocusRate();

    /** Cancels active RemoteTouch focus/tracking / re-centers AF via 0x9207 (0xD2E5). */
    public synchronized void cancelRemoteTouch() throws Exception {
        ensureConnected();
        byte[] press = SonyRemoteControl.encodeTypedValue(SonyRemoteControl.DTC_UINT16, 2L);
        byte[] release = SonyRemoteControl.encodeTypedValue(SonyRemoteControl.DTC_UINT16, 1L);
        try {
            transactWithData(SonyRemoteControl.OP_CONTROL_DEVICE, new long[]{SonyRemoteControl.CTRL_REMOTE_TOUCH_CANCEL}, press, 4_000);
            Thread.sleep(60);
        } finally {
            try {
                transactWithData(SonyRemoteControl.OP_CONTROL_DEVICE, new long[]{SonyRemoteControl.CTRL_REMOTE_TOUCH_CANCEL}, release, 3_000);
            } catch (Exception ignored) {
            }
        }
        log.info("remote", "已取消触屏跟踪/对焦 (0xD2E5)");
    }

    public synchronized boolean supportsLiveViewRemote() {
        return connection != null
                && (sessionMode == SessionMode.SONY_REMOTE_TRANSFER
                || sessionMode == SessionMode.SONY_REMOTE_LEGACY);
    }

    /**
     * Stream full-resolution file directly to OutputStream with zero large-buffer allocations.
     * Supports Sony RemoteTransfer 0x923D (4 MiB chunks) AND MTP GetPartialObject 0x101B / GetObject 0x1009.
     */
    public synchronized long streamPhotoTo(
            CameraItem.Photo photo,
            OutputStream outputStream,
            TransferProgress progress,
            AtomicBoolean cancelled) throws Exception {
        ensureConnected();
        long startNs = System.nanoTime();
        long totalWritten;
        String methodName;

        if (photo.isRemoteTransfer) {
            totalWritten = streamViaSonyRemoteTransfer(photo, outputStream, progress, cancelled);
            methodName = "RemoteTransfer(0x923D)";
        } else if (partialObjectSupported && photo.sizeBytes > 0 && photo.sizeBytes <= 0xFFFFFFFFL) {
            try {
                totalWritten = streamViaGetPartialObject(
                        photo.handle, photo.sizeBytes, outputStream, progress, cancelled);
                methodName = "GetPartialObject";
            } catch (PtpResponseException ptpErr) {
                if (ptpErr.responseCode == RESPONSE_OPERATION_NOT_SUPPORTED) {
                    partialObjectSupported = false;
                    log.warn("usb", "相机不支持 GetPartialObject(0x101B)，切换流式 GetObject(0x1009)");
                    totalWritten = streamViaGetObject(
                            photo.handle, photo.sizeBytes, outputStream, progress, cancelled);
                    methodName = "GetObject";
                } else {
                    throw ptpErr;
                }
            }
        } else {
            totalWritten = streamViaGetObject(
                    photo.handle, photo.sizeBytes, outputStream, progress, cancelled);
            methodName = "GetObject";
        }

        double seconds = Math.max(0.001, (System.nanoTime() - startNs) / 1_000_000_000.0);
        double mbps = (totalWritten / (1024.0 * 1024.0)) / seconds;
        log.info("transfer", String.format(
                Locale.US,
                "流式读取完成 %s 大小=%s 速度=%.1f MB/s (%s)",
                photo.filename,
                CameraItem.formatBytes(totalWritten),
                mbps,
                methodName));
        return totalWritten;
    }

    private long streamViaSonyRemoteTransfer(
            CameraItem.Photo photo,
            OutputStream outputStream,
            TransferProgress progress,
            AtomicBoolean cancelled) throws Exception {
        long totalSize = photo.sizeBytes;
        long fileParam = photo.remoteFileParam();
        long offset = 0L;
        int chunkSize = REMOTE_CHUNK_DEFAULT_BYTES; // 16 MiB chunks on Sony A1

        while (offset < totalSize) {
            if (cancelled != null && cancelled.get()) {
                throw new CancelledException();
            }
            long remaining = totalSize - offset;
            long want = Math.min(chunkSize, remaining);
            boolean isFinal = (offset + want) >= totalSize;
            long sizeParam = isFinal ? (want | 0x8000_0000L) : want;
            long offLo = offset & 0xFFFFFFFFL;
            long offHi = (offset >>> 32) & 0xFFFFFFFFL;
            long baseOffset = offset;

            long chunkWritten;
            try {
                chunkWritten = transactToStream(
                        SonyRemoteProtocol.OP_REMOTE_GET_CONTENTS_DATA,
                        new long[]{photo.remoteContentId, fileParam, offLo, offHi, sizeParam},
                        null,
                        outputStream,
                        (chunkBytes, ignored) -> {
                            if (progress != null) {
                                progress.onProgress(baseOffset + chunkBytes, totalSize);
                            }
                        },
                        cancelled,
                        45_000);
            } catch (Exception err) {
                if (err instanceof CancelledException || !isConnected()) {
                    throw err;
                }
                if (offset == 0 && chunkSize > PARTIAL_CHUNK_DEFAULT_BYTES) {
                    chunkSize = PARTIAL_CHUNK_DEFAULT_BYTES;
                    log.warn("transfer", "16 MiB 分块受限，降级 4 MiB：" + err.getMessage());
                    continue;
                }
                if (offset == 0 && chunkSize > PARTIAL_CHUNK_FALLBACK_BYTES) {
                    chunkSize = PARTIAL_CHUNK_FALLBACK_BYTES;
                    log.warn("transfer", "4 MiB 分块受限，降级 1 MiB：" + err.getMessage());
                    continue;
                }
                throw err;
            }
            if (chunkWritten <= 0) break;
            offset += chunkWritten;
            if (progress != null) {
                progress.onProgress(offset, totalSize);
            }
        }
        return offset;
    }

    private long streamViaGetPartialObject(
            long handle,
            long totalSize,
            OutputStream outputStream,
            TransferProgress progress,
            AtomicBoolean cancelled) throws Exception {
        long offset = 0L;
        int chunkSize = PARTIAL_CHUNK_DEFAULT_BYTES;

        while (offset < totalSize) {
            if (cancelled != null && cancelled.get()) {
                throw new CancelledException();
            }
            long remaining = totalSize - offset;
            long requestBytes = Math.min(chunkSize, remaining);
            long baseOffset = offset;
            long chunkWritten;
            try {
                chunkWritten = transactToStream(
                        OP_GET_PARTIAL_OBJECT,
                        new long[]{handle, offset, requestBytes},
                        null,
                        outputStream,
                        (chunkBytes, ignored) -> {
                            if (progress != null) {
                                progress.onProgress(baseOffset + chunkBytes, totalSize);
                            }
                        },
                        cancelled,
                        45_000);
            } catch (Exception err) {
                if (err instanceof CancelledException || err instanceof PtpResponseException) {
                    throw err;
                }
                if (offset == 0 && chunkSize > PARTIAL_CHUNK_FALLBACK_BYTES) {
                    chunkSize = PARTIAL_CHUNK_FALLBACK_BYTES;
                    log.warn("transfer", "4 MiB 分块失败，降级为 1 MiB 分块重试：" + err.getMessage());
                    continue;
                }
                throw err;
            }
            if (chunkWritten <= 0) break;
            offset += chunkWritten;
            if (progress != null) {
                progress.onProgress(offset, totalSize);
            }
        }
        return offset;
    }

    private long streamViaGetObject(
            long handle,
            long expectedSize,
            OutputStream outputStream,
            TransferProgress progress,
            AtomicBoolean cancelled) throws Exception {
        return transactToStream(
                OP_GET_OBJECT,
                new long[]{handle},
                null,
                outputStream,
                (written, containerTotal) -> {
                    if (progress != null) {
                        long denom = expectedSize > 0 ? expectedSize : containerTotal;
                        progress.onProgress(written, denom);
                    }
                },
                cancelled,
                180_000);
    }

    private boolean hasSonyModeSelectionPrompt(UsbManager manager) {
        for (UsbDevice candidate : manager.getDeviceList().values()) {
            if (candidate.getVendorId() == SonyCameraProfiles.VENDOR_SONY
                    && candidate.getProductId() == SONY_MODE_SELECT_PID) {
                return true;
            }
        }
        return false;
    }

    private UsbDevice findCameraDevice(UsbManager manager) {
        UsbDevice genericFallback = null;
        for (UsbDevice candidate : manager.getDeviceList().values()) {
            if (!SonyCameraProfiles.isSupportedCamera(candidate)) continue;
            if (candidate.getVendorId() == SonyCameraProfiles.VENDOR_SONY) {
                return candidate;
            }
            if (genericFallback == null) {
                genericFallback = candidate;
            }
        }
        return genericFallback;
    }

    private void openSessionWithRecovery(PermissionRequester requester) throws Exception {
        Exception lastError = null;
        boolean isSony = connectedDevice != null
                && connectedDevice.getVendorId() == SonyCameraProfiles.VENDOR_SONY;
        for (int attempt = 1; attempt <= CONNECT_ATTEMPTS; attempt++) {
            transactionId = 0;
            try {
                if (attempt == 1 && !isSony) {
                    // Never send PTP_USB_REQUEST_RESET (0x66) to Sony A1: it drops Sony's USB bus!
                    resetPtpDevice();
                    Thread.sleep(150);
                }
                if (attempt >= 2) {
                    // If async UsbRequest timed out on stale pipe, use synchronous bulkTransfer for handshake
                    syncTransport = true;
                }
                log.info("usb", "正在初始化 " + getCameraName()
                        + " PTP 会话（第 " + attempt + "/" + CONNECT_ATTEMPTS + " 次）");
                transactToBytes(OP_OPEN_SESSION, new long[]{1}, attempt == 1 ? 5_000 : 8_000);
                // Handshake succeeded; restore fast async DMA for Sony bulk transfers if attempt 1 worked
                if (attempt >= 2 && isSony) {
                    syncTransport = false;
                }
                log.info("usb", getCameraName() + " PTP 会话已建立");
                return;
            } catch (Exception error) {
                lastError = error;
                log.warn("usb", "会话初始化失败（第 " + attempt + " 次）：" + error.getMessage());
                if (attempt == CONNECT_ATTEMPTS) break;
                recoverUsbTransport(attempt, requester, isSony);
            }
        }
        throw new Exception(
                getCameraName() + " USB/PTP 会话初始化失败："
                        + (lastError != null ? lastError.getMessage() : "未知错误"),
                lastError);
    }

    private void openFreshTransport(UsbDevice device, PermissionRequester requester) throws Exception {
        closeConnectionOnly();
        syncTransport = false;
        if (usbManager == null
                || (!usbManager.hasPermission(device)
                && !requester.ensureUsbPermission(usbManager, device))) {
            throw new Exception("未获得 " + getCameraName() + " 的 USB 访问权限。");
        }
        UsbInterface selectedInterface = null;
        UsbEndpoint selectedIn = null;
        UsbEndpoint selectedOut = null;
        for (int i = 0; i < device.getInterfaceCount(); i++) {
            UsbInterface candidate = device.getInterface(i);
            if (candidate.getInterfaceClass() != UsbConstants.USB_CLASS_STILL_IMAGE) continue;
            UsbEndpoint in = null;
            UsbEndpoint out = null;
            for (int e = 0; e < candidate.getEndpointCount(); e++) {
                UsbEndpoint ep = candidate.getEndpoint(e);
                if (ep.getType() != UsbConstants.USB_ENDPOINT_XFER_BULK) continue;
                if (ep.getDirection() == UsbConstants.USB_DIR_IN) in = ep;
                else if (ep.getDirection() == UsbConstants.USB_DIR_OUT) out = ep;
            }
            if (in != null && out != null) {
                selectedInterface = candidate;
                selectedIn = in;
                selectedOut = out;
                break;
            }
        }
        if (selectedInterface == null) {
            throw new Exception(getCameraName() + " 未暴露可用的 PTP/MTP USB 接口。");
        }

        UsbDeviceConnection opened = usbManager.openDevice(device);
        if (opened == null || !opened.claimInterface(selectedInterface, true)) {
            if (opened != null) opened.close();
            throw new Exception("无法占用 " + getCameraName() + " USB 接口，请关闭其他占用相机的应用后重试。");
        }
        if (selectedInterface.getAlternateSetting() != 0 && !opened.setInterface(selectedInterface)) {
            opened.releaseInterface(selectedInterface);
            opened.close();
            throw new Exception(getCameraName() + " 无法切换到 PTP 接口配置。");
        }

        connection = opened;
        cameraInterface = selectedInterface;
        bulkIn = selectedIn;
        bulkOut = selectedOut;
        clearEndpointHalt(bulkIn);
        clearEndpointHalt(bulkOut);
        drainStaleBulkIn(opened, selectedIn);
        log.info("usb", String.format(
                Locale.US,
                "USB 已打开 %s (VID=0x%04X PID=0x%04X) iface=%d in=0x%02X/%d out=0x%02X/%d chunk=%d",
                getCameraName(),
                device.getVendorId(),
                device.getProductId(),
                cameraInterface.getId(),
                bulkIn.getAddress(),
                bulkIn.getMaxPacketSize(),
                bulkOut.getAddress(),
                bulkOut.getMaxPacketSize(),
                USB_BULK_CHUNK_BYTES));
    }

    /** Drains any leftover unread IN packet from a previously killed session without resetting USB. */
    private void drainStaleBulkIn(UsbDeviceConnection conn, UsbEndpoint inEp) {
        if (conn == null || inEp == null) return;
        byte[] junk = new byte[4096];
        for (int i = 0; i < 4; i++) {
            int n = conn.bulkTransfer(inEp, junk, junk.length, 40);
            if (n <= 0) break;
            log.info("usb", "已清理残留 USB 缓冲 " + n + " B");
        }
    }

    private void recoverUsbTransport(
            int failedAttempt,
            PermissionRequester requester,
            boolean isSony) throws Exception {
        boolean reset = false;
        if (!isSony) {
            reset = resetPtpDevice();
        } else {
            clearEndpointHalt(bulkIn);
            clearEndpointHalt(bulkOut);
            drainStaleBulkIn(connection, bulkIn);
        }
        log.info("usb", "重建 USB 传输（"
                + (isSony ? "Sony 安全清管" : ("复位=" + (reset ? "成功" : "未确认")))
                + "，轮次=" + failedAttempt + "）");
        closeConnectionOnly();
        Thread.sleep(300L * failedAttempt);

        UsbDevice device = waitForCurrentCamera(3_000);
        if (device == null) {
            throw new Exception(getCameraName() + " 在恢复期间已断开，请重新插拔数据线。");
        }
        Exception openError = null;
        long deadline = System.currentTimeMillis() + 3_000;
        do {
            try {
                openFreshTransport(device, requester);
                openError = null;
                break;
            } catch (Exception err) {
                openError = err;
                Thread.sleep(200);
                UsbDevice refreshed = waitForCurrentCamera(400);
                if (refreshed != null) device = refreshed;
            }
        } while (System.currentTimeMillis() < deadline);
        if (openError != null) {
            throw new Exception(getCameraName() + " USB 重建失败：" + openError.getMessage(), openError);
        }
        Thread.sleep(150);
    }

    private UsbDevice waitForCurrentCamera(long timeoutMillis) throws InterruptedException {
        if (usbManager == null || connectedDevice == null) return null;
        int vid = connectedDevice.getVendorId();
        int pid = connectedDevice.getProductId();
        long deadline = System.currentTimeMillis() + timeoutMillis;
        do {
            for (UsbDevice candidate : usbManager.getDeviceList().values()) {
                if (candidate.getVendorId() == vid && candidate.getProductId() == pid) {
                    return candidate;
                }
            }
            Thread.sleep(100);
        } while (System.currentTimeMillis() < deadline);
        return null;
    }

    private void closeTransport() {
        closeConnectionOnly();
        synchronized (closeLock) {
            usbManager = null;
            connectedDevice = null;
            profile = null;
            sessionMode = SessionMode.DISCONNECTED;
        }
    }

    private void closeConnectionOnly() {
        UsbDeviceConnection conn;
        UsbInterface iface;
        UsbRequest inReq;
        UsbRequest outReq;
        synchronized (closeLock) {
            syncTransport = false;
            maxSingleUrbBytes = USB_LIVE_SINGLE_URB_BYTES;
            inReq = cachedInRequest;
            outReq = cachedOutRequest;
            cachedInRequest = null;
            cachedInConn = null;
            cachedInEp = null;
            cachedOutRequest = null;
            cachedOutConn = null;
            cachedOutEp = null;
            conn = connection;
            iface = cameraInterface;
            connection = null;
            cameraInterface = null;
            bulkIn = null;
            bulkOut = null;
        }
        closeQuietRequest(inReq);
        closeQuietRequest(outReq);
        if (conn != null) {
            if (iface != null) {
                try {
                    conn.releaseInterface(iface);
                } catch (RuntimeException ignored) {
                }
            }
            try {
                conn.close();
            } catch (RuntimeException ignored) {
            }
        }
    }

    private byte[] transactToBytes(int operation, long[] params, int timeout) throws Exception {
        ByteArrayOutputStream baos = new ByteArrayOutputStream(4096);
        transactToStream(operation, params, null, baos, null, null, timeout);
        return baos.toByteArray();
    }

    private byte[] transactWithData(int operation, long[] params, byte[] outgoingData, int timeout) throws Exception {
        ByteArrayOutputStream baos = new ByteArrayOutputStream(256);
        transactToStream(operation, params, outgoingData, baos, null, null, timeout);
        return baos.toByteArray();
    }

    private int[] lastResponseParams = new int[0];

    private int[] transactWithDataParams(int operation, long[] params, byte[] outgoingData, int timeout) throws Exception {
        transactToStream(operation, params, outgoingData, null, null, null, timeout);
        return lastResponseParams;
    }

    private long transactToStream(
            int operation,
            long[] params,
            byte[] outgoingData,
            OutputStream dataOut,
            TransferProgress progress,
            AtomicBoolean cancelled,
            int timeout) throws Exception {
        ensureConnectedForOperation(operation);
        int current;
        if (operation == OP_OPEN_SESSION) {
            transactionId = 0;
            current = 0;
        } else {
            current = ++transactionId;
        }

        sendContainer(TYPE_COMMAND, operation, current, parameterBytes(params), timeout);
        if (outgoingData != null) {
            sendContainer(TYPE_DATA, operation, current, outgoingData, timeout);
        }

        ContainerHeader first = receiveContainerToStream(dataOut, progress, cancelled, timeout);
        long dataBytesWritten = 0L;
        ContainerHeader response = first;
        if (first.type == TYPE_DATA) {
            dataBytesWritten = first.payloadBytesWritten;
            response = receiveContainerToStream(null, null, null, timeout);
        }
        if (first.transaction != current || response.transaction != current) {
            throw new Exception(String.format(
                    Locale.US,
                    "%s 返回了不匹配的 PTP 事务编号（期望 %d，收到 %d/%d）。",
                    getCameraName(), current, first.transaction, response.transaction));
        }
        if (response.type != TYPE_RESPONSE) {
            throw new Exception(getCameraName() + " 返回了无效的 PTP 响应包。");
        }
        if (response.code != RESPONSE_OK
                && !(operation == OP_OPEN_SESSION && response.code == RESPONSE_SESSION_ALREADY_OPEN)) {
            throw new PtpResponseException(getCameraName(), operation, response.code);
        }
        lastResponseParams = response.params;
        return dataBytesWritten;
    }

    private void sendContainer(int type, int code, int current, byte[] payload, int timeout) throws Exception {
        int size = 12 + payload.length;
        ByteBuffer packet = ByteBuffer.allocate(size).order(ByteOrder.LITTLE_ENDIAN);
        packet.putInt(size);
        packet.putShort((short) type);
        packet.putShort((short) code);
        packet.putInt(current);
        packet.put(payload);
        byte[] bytes = packet.array();
        int offset = 0;
        boolean recovered = false;
        while (offset < bytes.length) {
            int requested = Math.min(USB_BULK_CHUNK_BYTES, bytes.length - offset);
            int sent;
            try {
                sent = transferWithFallback(bulkOut, bytes, offset, requested, timeout);
            } catch (Exception error) {
                if (!recovered && clearEndpointHalt(bulkOut)) {
                    recovered = true;
                    continue;
                }
                throw new Exception("发送 USB 命令失败：" + error.getMessage(), error);
            }
            if (sent <= 0) {
                if (!recovered && clearEndpointHalt(bulkOut)) {
                    recovered = true;
                    continue;
                }
                throw new Exception("发送 USB 命令返回 " + sent);
            }
            offset += sent;
        }
    }

    private ContainerHeader receiveContainerToStream(
            OutputStream outputStream,
            TransferProgress progress,
            AtomicBoolean cancelled,
            int timeout) throws Exception {
        LiveViewBuffer live = outputStream instanceof LiveViewBuffer lv ? lv : null;
        // PTP transactions are serialized. A response has no data stream, so it can
        // reuse the transfer scratch array without touching the frame being decoded.
        byte[] buffer = live != null ? live.firstChunk() : reusableTransferArray;
        int received = 0;
        boolean recovered = false;
        int zlpRetries = 0;

        int firstCap = live != null
                ? Math.min(buffer.length, syncTransport ? USB_BULK_CHUNK_BYTES : maxSingleUrbBytes)
                : USB_BULK_CHUNK_BYTES;

        while (received < 12) {
            int requested = firstCap - received;
            int count = readChunkWithRecovery(buffer, received, requested, timeout, recovered, zlpRetries < 2);
            if (count == 0) {
                // USB Zero-Length Packet (ZLP) after an exact maxPacketSize-aligned container
                zlpRetries++;
                continue;
            }
            if (count < 0) {
                recovered = true;
                continue;
            }
            received += count;
        }

        ByteBuffer header = ByteBuffer.wrap(buffer, 0, 12).order(ByteOrder.LITTLE_ENDIAN);
        long total = header.getInt() & 0xFFFFFFFFL;
        int type = header.getShort() & 0xFFFF;
        int code = header.getShort() & 0xFFFF;
        int returnedTx = header.getInt();

        if (total < 12) {
            throw new Exception(getCameraName() + " 返回的 PTP 容器长度无效：" + total);
        }

        long payloadTotal = total - 12L;
        long payloadWritten = 0L;
        byte[] respParamBytes = (type == TYPE_RESPONSE && outputStream == null && payloadTotal >= 4 && payloadTotal <= 20)
                ? new byte[(int) payloadTotal]
                : null;
        int initialPayload = (int) Math.min(received - 12, payloadTotal);
        if (live != null) {
            live.acceptFirstChunk(initialPayload);
            // A split container must not overwrite its own first chunk.
            buffer = reusableTransferArray;
        }
        if (initialPayload > 0) {
            if (respParamBytes != null) {
                System.arraycopy(buffer, 12, respParamBytes, 0, initialPayload);
            } else if (live == null && outputStream != null) {
                outputStream.write(buffer, 12, initialPayload);
            }
            payloadWritten += initialPayload;
            if (progress != null) {
                progress.onProgress(payloadWritten, payloadTotal);
            }
        }

        long remaining = payloadTotal - payloadWritten;
        long lastProgressBytes = payloadWritten;

        // High-speed USB 3.2 pipelined multi-URB path (4 x 256 KiB = 1 MiB in-flight simultaneously!)
        if (!syncTransport && remaining >= (long) USB_BULK_CHUNK_BYTES * 2L && Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            payloadWritten = streamRemainingPipelined(
                    outputStream,
                    payloadTotal,
                    payloadWritten,
                    remaining,
                    progress,
                    cancelled,
                    timeout);
            return new ContainerHeader(type, code, returnedTx, payloadWritten, NO_PARAMS);
        }

        while (remaining > 0) {
            if (cancelled != null && cancelled.get()) {
                throw new CancelledException();
            }
            int toRead = (int) Math.min(buffer.length, remaining);
            int count = readChunkWithRecovery(buffer, 0, toRead, timeout, recovered, false);
            if (count < 0) {
                recovered = true;
                continue;
            }
            int valid = (int) Math.min(count, remaining);
            if (respParamBytes != null && valid > 0) {
                System.arraycopy(buffer, 0, respParamBytes, (int) payloadWritten, valid);
            } else if (outputStream != null && valid > 0) {
                outputStream.write(buffer, 0, valid);
            }
            payloadWritten += valid;
            remaining -= valid;
            if (progress != null && (payloadWritten - lastProgressBytes >= 512 * 1024 || remaining == 0)) {
                lastProgressBytes = payloadWritten;
                progress.onProgress(payloadWritten, payloadTotal);
            }
        }

        int[] parsedParams = NO_PARAMS;
        if (respParamBytes != null && payloadWritten >= 4) {
            int n = (int) (payloadWritten / 4);
            parsedParams = new int[n];
            ByteBuffer pb = ByteBuffer.wrap(respParamBytes).order(ByteOrder.LITTLE_ENDIAN);
            for (int i = 0; i < n; i++) parsedParams[i] = pb.getInt();
        }
        return new ContainerHeader(type, code, returnedTx, payloadWritten, parsedParams);
    }

    /**
     * Multi-URB pipelined USB 3.2 bulk IN reader: keeps up to 4 x 256 KiB UsbRequests queued
     * in kernel xHCI DMA simultaneously while writing completed chunks to OutputStream.
     */
    private long streamRemainingPipelined(
            OutputStream outputStream,
            long payloadTotal,
            long alreadyWritten,
            long remainingToRead,
            TransferProgress progress,
            AtomicBoolean cancelled,
            int timeout) throws Exception {
        UsbDeviceConnection active = connection;
        UsbEndpoint endpoint = bulkIn;
        if (active == null || endpoint == null) {
            throw new Exception("USB 传输尚未打开。");
        }

        UsbRequest[] requests = new UsbRequest[PIPELINE_DEPTH];
        int[] reqSizes = new int[PIPELINE_DEPTH];
        ArrayDeque<Integer> inFlight = new ArrayDeque<>(PIPELINE_DEPTH);
        long bytesQueued = 0L;
        long bytesWritten = alreadyWritten;
        long lastProgressBytes = alreadyWritten;

        try {
            for (int i = 0; i < PIPELINE_DEPTH; i++) {
                UsbRequest r = new UsbRequest();
                if (!r.initialize(active, endpoint)) {
                    r.close();
                    throw new Exception("无法初始化异步 USB 请求。");
                }
                requests[i] = r;
            }

            // Prime the pipeline with up to PIPELINE_DEPTH x 256 KiB URBs
            for (int i = 0; i < PIPELINE_DEPTH && bytesQueued < remainingToRead; i++) {
                int want = (int) Math.min(USB_BULK_CHUNK_BYTES, remainingToRead - bytesQueued);
                ByteBuffer buf = pipelineBuffers[i];
                buf.clear();
                buf.limit(want);
                if (!requests[i].queue(buf)) {
                    throw new Exception("无法提交异步 USB 请求。");
                }
                reqSizes[i] = want;
                bytesQueued += want;
                inFlight.addLast(i);
            }

            while (!inFlight.isEmpty()) {
                if (cancelled != null && cancelled.get()) {
                    throw new CancelledException();
                }
                int slot = inFlight.removeFirst();
                UsbRequest expected = requests[slot];
                UsbRequest finished;
                try {
                    finished = active.requestWait(timeout);
                } catch (TimeoutException err) {
                    throw new Exception("等待异步 USB 请求 " + timeout + " ms 超时。", err);
                }
                if (finished != expected) {
                    throw new Exception("异步 USB 请求未返回有效的完成结果。");
                }
                ByteBuffer buf = pipelineBuffers[slot];
                int transferred = buf.position();
                if (transferred <= 0) {
                    throw new Exception("USB 流水线读取返回 " + transferred);
                }

                // Copy into reusable byte[] and immediately re-queue this slot BEFORE blocking on disk write!
                buf.flip();
                buf.get(reusableTransferArray, 0, transferred);

                // If kernel returned a short read (< requested), credit shortfall back to bytesQueued
                if (transferred < reqSizes[slot]) {
                    bytesQueued -= (reqSizes[slot] - transferred);
                }

                if (bytesQueued < remainingToRead && !(cancelled != null && cancelled.get())) {
                    int nextWant = (int) Math.min(USB_BULK_CHUNK_BYTES, remainingToRead - bytesQueued);
                    buf.clear();
                    buf.limit(nextWant);
                    if (!expected.queue(buf)) {
                        throw new Exception("无法提交异步 USB 请求。");
                    }
                    reqSizes[slot] = nextWant;
                    bytesQueued += nextWant;
                    inFlight.addLast(slot);
                }

                if (outputStream != null) {
                    outputStream.write(reusableTransferArray, 0, transferred);
                }
                bytesWritten += transferred;

                if (bytesWritten >= payloadTotal) {
                    break;
                }

                if (progress != null && (bytesWritten - lastProgressBytes >= 512 * 1024 || bytesWritten >= payloadTotal)) {
                    lastProgressBytes = bytesWritten;
                    progress.onProgress(bytesWritten, payloadTotal);
                }
            }
            return bytesWritten;
        } finally {
            while (!inFlight.isEmpty()) {
                int slot = inFlight.removeFirst();
                try {
                    requests[slot].cancel();
                    active.requestWait(500);
                } catch (RuntimeException | TimeoutException ignored) {
                }
            }
            for (UsbRequest r : requests) {
                if (r != null) {
                    try {
                        r.close();
                    } catch (RuntimeException ignored) {
                    }
                }
            }
        }
    }

    private int readChunkWithRecovery(
            byte[] buffer,
            int offset,
            int length,
            int timeout,
            boolean alreadyRecovered,
            boolean allowZlp) throws Exception {
        try {
            int count = transferWithFallback(bulkIn, buffer, offset, length, timeout);
            if (count == 0 && allowZlp) {
                return 0;
            }
            if (count <= 0) {
                if (!alreadyRecovered && clearEndpointHalt(bulkIn)) {
                    return -1;
                }
                throw new Exception("读取 USB 数据返回 " + count);
            }
            return count;
        } catch (Exception error) {
            if (!alreadyRecovered && clearEndpointHalt(bulkIn)) {
                return -1;
            }
            throw new Exception("读取 USB 数据失败：" + error.getMessage(), error);
        }
    }

    private int transferWithFallback(
            UsbEndpoint endpoint,
            byte[] bytes,
            int offset,
            int length,
            int timeout) throws Exception {
        UsbDeviceConnection active = connection;
        if (active == null || endpoint == null) {
            throw new Exception("USB 传输尚未打开。");
        }
        boolean input = endpoint.getDirection() == UsbConstants.USB_DIR_IN;
        if (syncTransport) {
            return transferViaBulkTransfer(active, endpoint, bytes, offset, length, timeout, input);
        }
        try {
            return transferViaUsbRequest(active, endpoint, bytes, offset, length, timeout, input);
        } catch (Exception asyncError) {
            if (!isAsyncDegradable(asyncError)) throw asyncError;
            log.warn("usb", String.format(
                    Locale.US,
                    "UsbRequest 异步异常，降级为同步 bulkTransfer（端点=0x%02X）：%s",
                    endpoint.getAddress(), asyncError.getMessage()));
            try {
                clearEndpointHalt(endpoint);
                int result = transferViaBulkTransfer(
                        active, endpoint, bytes, offset, length, timeout, input);
                syncTransport = true;
                log.info("usb", String.format(
                        Locale.US,
                        "已切换并锁定同步 bulkTransfer 模式（传输=%d 字节）",
                        result));
                return result;
            } catch (Exception syncError) {
                // No command reached the camera. A smaller data request cannot repair
                // an unusable OUT endpoint. Let the UI reconnect and rescan for fresh IDs.
                if (!input && asyncError instanceof UsbQueueException
                        && sessionMode == SessionMode.SONY_REMOTE_TRANSFER && active == connection) {
                    forceDisconnect("USB 命令提交失败，同步重试也失败：" + syncError.getMessage());
                    throw new IOException("相机 USB 连接失效，请重新连接后重试", syncError);
                }
                asyncError.addSuppressed(syncError);
                throw asyncError;
            }
        }
    }

    private static final class UsbQueueException extends IOException {
        UsbQueueException() {
            super("无法提交异步 USB 请求。");
        }
    }

    private static boolean isAsyncDegradable(Exception error) {
        if (error == null || error.getMessage() == null) return false;
        String msg = error.getMessage();
        return msg.contains("超时")
                || msg.contains("未返回有效的完成结果")
                || msg.contains("无法初始化异步 USB 请求")
                || msg.contains("无法提交异步 USB 请求");
    }

    private static void closeQuietRequest(UsbRequest req) {
        if (req == null) return;
        try {
            req.close();
        } catch (RuntimeException ignored) {
        }
    }

    private UsbRequest acquireCachedRequest(
            UsbDeviceConnection active, UsbEndpoint endpoint, boolean input) throws Exception {
        synchronized (closeLock) {
            if (active != connection) throw new Exception("USB 传输尚未打开。");
            UsbRequest cur = input ? cachedInRequest : cachedOutRequest;
            UsbDeviceConnection curConn = input ? cachedInConn : cachedOutConn;
            UsbEndpoint curEp = input ? cachedInEp : cachedOutEp;
            if (cur != null && curConn == active && curEp == endpoint) {
                return cur;
            }
            if (cur != null) {
                closeQuietRequest(cur);
            }
            UsbRequest fresh = new UsbRequest();
            if (!fresh.initialize(active, endpoint)) {
                closeQuietRequest(fresh);
                throw new Exception("无法初始化异步 USB 请求。");
            }
            if (input) {
                cachedInRequest = fresh;
                cachedInConn = active;
                cachedInEp = endpoint;
            } else {
                cachedOutRequest = fresh;
                cachedOutConn = active;
                cachedOutEp = endpoint;
            }
            return fresh;
        }
    }

    private void discardCachedRequest(UsbRequest target, boolean input) {
        UsbRequest toClose = null;
        synchronized (closeLock) {
            if (input && cachedInRequest == target) {
                toClose = cachedInRequest;
                cachedInRequest = null;
                cachedInConn = null;
                cachedInEp = null;
            } else if (!input && cachedOutRequest == target) {
                toClose = cachedOutRequest;
                cachedOutRequest = null;
                cachedOutConn = null;
                cachedOutEp = null;
            }
        }
        closeQuietRequest(toClose != null ? toClose : target);
    }

    private int transferViaUsbRequest(
            UsbDeviceConnection active,
            UsbEndpoint endpoint,
            byte[] bytes,
            int offset,
            int length,
            int timeout,
            boolean input) throws Exception {
        int want = length;
        if (want > reusableDirectBuffer.capacity()) {
            want = reusableDirectBuffer.capacity();
        }
        ByteBuffer buffer = reusableDirectBuffer;
        buffer.clear();
        buffer.limit(want);
        if (!input) {
            buffer.put(bytes, offset, want);
            buffer.flip();
        }
        UsbRequest request = acquireCachedRequest(active, endpoint, input);
        boolean queued = false;
        boolean completed = false;
        try {
            if (!request.queue(buffer)) {
                // If kernel rejected a >256 KiB single-URB read, permanently clamp to 256 KiB and retry once.
                if (input && want > USB_BULK_CHUNK_BYTES) {
                    maxSingleUrbBytes = USB_BULK_CHUNK_BYTES;
                    want = USB_BULK_CHUNK_BYTES;
                    buffer.clear();
                    buffer.limit(want);
                    if (!request.queue(buffer)) {
                        throw new UsbQueueException();
                    }
                } else {
                    throw new UsbQueueException();
                }
            }
            queued = true;
            UsbRequest finished;
            try {
                finished = active.requestWait(timeout);
            } catch (TimeoutException err) {
                throw new Exception("等待异步 USB 请求 " + timeout + " ms 超时。", err);
            }
            if (finished != request) {
                throw new Exception("异步 USB 请求未返回有效的完成结果。");
            }
            completed = true;
            int transferred = buffer.position();
            if (input && transferred > 0) {
                buffer.flip();
                buffer.get(bytes, offset, transferred);
            }
            return transferred;
        } catch (Exception err) {
            if (queued && !completed) {
                try {
                    request.cancel();
                    active.requestWait(750);
                } catch (RuntimeException | TimeoutException ignored) {
                }
            }
            discardCachedRequest(request, input);
            throw err;
        }
    }

    private int transferViaBulkTransfer(
            UsbDeviceConnection active,
            UsbEndpoint endpoint,
            byte[] bytes,
            int offset,
            int length,
            int timeout,
            boolean input) {
        int transferred = active.bulkTransfer(endpoint, bytes, offset, length, timeout);
        if (transferred < 0) {
            throw new RuntimeException((input ? "同步 bulkTransfer 读取失败，错误码=" : "同步 bulkTransfer 写入失败，错误码=") + transferred);
        }
        return transferred;
    }

    private boolean clearEndpointHalt(UsbEndpoint endpoint) {
        if (connection == null || endpoint == null) return false;
        int requestType = UsbConstants.USB_DIR_OUT
                | UsbConstants.USB_TYPE_STANDARD
                | USB_RECIPIENT_ENDPOINT;
        return connection.controlTransfer(
                requestType,
                USB_REQUEST_CLEAR_FEATURE,
                USB_FEATURE_ENDPOINT_HALT,
                endpoint.getAddress(),
                null,
                0,
                1_000) >= 0;
    }

    private boolean resetPtpDevice() {
        if (connection == null || cameraInterface == null) return false;
        int requestType = UsbConstants.USB_DIR_OUT
                | UsbConstants.USB_TYPE_CLASS
                | USB_RECIPIENT_INTERFACE;
        return connection.controlTransfer(
                requestType,
                PTP_USB_REQUEST_RESET,
                0,
                cameraInterface.getId(),
                null,
                0,
                2_000) >= 0;
    }

    private static byte[] parameterBytes(long[] params) {
        if (params == null || params.length == 0) return new byte[0];
        ByteBuffer buffer = ByteBuffer.allocate(params.length * 4).order(ByteOrder.LITTLE_ENDIAN);
        for (long value : params) buffer.putInt((int) value);
        return buffer.array();
    }

    private void ensureConnected() throws Exception {
        if (connection == null) throw new Exception("请先连接 USB 相机。");
    }

    private void ensureConnectedForOperation(int operation) throws Exception {
        if (operation != OP_OPEN_SESSION) ensureConnected();
        else if (connection == null) throw new Exception("无法打开 USB 相机连接。");
    }

    private static final int[] NO_PARAMS = new int[0];

    private static final class ContainerHeader {
        final int type;
        final int code;
        final int transaction;
        final long payloadBytesWritten;
        final int[] params;

        ContainerHeader(int type, int code, int transaction, long payloadBytesWritten, int[] params) {
            this.type = type;
            this.code = code;
            this.transaction = transaction;
            this.payloadBytesWritten = payloadBytesWritten;
            this.params = params != null ? params : NO_PARAMS;
        }
    }

    public static final class PtpResponseException extends Exception {
        public final int operation;
        public final int responseCode;

        PtpResponseException(String cameraName, int operation, int responseCode) {
            super(String.format(
                    Locale.US,
                    "%s PTP 错误 0x%04X（操作 0x%04X）",
                    cameraName, responseCode, operation));
            this.operation = operation;
            this.responseCode = responseCode;
        }
    }

    public static final class CancelledException extends IOException {
        public CancelledException() {
            super("传输已取消");
        }
    }
}
