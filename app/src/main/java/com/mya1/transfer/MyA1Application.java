package com.mya1.transfer;

import android.app.Application;
import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.hardware.usb.UsbDevice;
import android.hardware.usb.UsbManager;
import android.os.Build;
import android.os.Handler;
import android.os.Looper;

import com.google.android.material.color.DynamicColors;
import com.mya1.transfer.cache.BoundedDiskCache;
import com.mya1.transfer.cache.ThumbnailLoader;
import com.mya1.transfer.export.ImportedGalleryRepository;
import com.mya1.transfer.export.MediaStoreExporter;
import com.mya1.transfer.ptp.CameraItem;
import com.mya1.transfer.ptp.DiagnosticLog;
import com.mya1.transfer.ptp.PtpTransport;

import java.io.File;
import java.util.concurrent.CopyOnWriteArrayList;

/** Application root applying Material 3 Dynamic Colors and owning USB/cache singletons. */
public final class MyA1Application extends Application {
    private DiagnosticLog diagnosticLog;
    private PtpTransport ptpTransport;
    private BoundedDiskCache thumbDiskCache;
    private BoundedDiskCache previewDiskCache;
    private ThumbnailLoader thumbnailLoader;
    private MediaStoreExporter mediaStoreExporter;
    private ImportedGalleryRepository importedGalleryRepository;

    private volatile CameraItem.Snapshot currentSnapshot;
    private volatile java.util.List<CameraItem.GalleryEntry> activeGalleryEntries =
            java.util.Collections.emptyList();

    private final Handler mainHandler = new Handler(Looper.getMainLooper());
    private final CopyOnWriteArrayList<Runnable> usbDetachListeners = new CopyOnWriteArrayList<>();

    private final BroadcastReceiver globalUsbDetachReceiver = new BroadcastReceiver() {
        @Override
        public void onReceive(Context context, Intent intent) {
            if (!UsbManager.ACTION_USB_DEVICE_DETACHED.equals(intent.getAction())) return;
            UsbDevice detached = Build.VERSION.SDK_INT >= 33
                    ? intent.getParcelableExtra(UsbManager.EXTRA_DEVICE, UsbDevice.class)
                    : intent.getParcelableExtra(UsbManager.EXTRA_DEVICE);
            if (!ptpTransport.matchesConnectedDevice(detached)) return;

            // Immediately perform non-blocking software USB disconnect on physical detach
            thumbnailLoader.clearPendingQueue();
            ptpTransport.forceDisconnect("检测到 USB 物理断开，已主动释放软件连接");
            currentSnapshot = null;
            activeGalleryEntries = java.util.Collections.emptyList();
            for (Runnable listener : usbDetachListeners) {
                mainHandler.post(listener);
            }
        }
    };

    @Override
    public void onCreate() {
        super.onCreate();
        DynamicColors.applyToActivitiesIfAvailable(this);

        diagnosticLog = new DiagnosticLog();
        ptpTransport = new PtpTransport(this, diagnosticLog);
        thumbDiskCache = new BoundedDiskCache(
                new File(getCacheDir(), "thumb_cache"),
                BoundedDiskCache.THUMB_CACHE_MAX_BYTES);
        previewDiskCache = new BoundedDiskCache(
                new File(getCacheDir(), "preview_cache"),
                BoundedDiskCache.PREVIEW_CACHE_MAX_BYTES);
        thumbnailLoader = new ThumbnailLoader(ptpTransport, thumbDiskCache, diagnosticLog);
        mediaStoreExporter = new MediaStoreExporter(this, ptpTransport, diagnosticLog);
        importedGalleryRepository = new ImportedGalleryRepository(this);

        IntentFilter detachFilter = new IntentFilter(UsbManager.ACTION_USB_DEVICE_DETACHED);
        if (Build.VERSION.SDK_INT >= 33) {
            registerReceiver(globalUsbDetachReceiver, detachFilter, Context.RECEIVER_NOT_EXPORTED);
        } else {
            registerReceiver(globalUsbDetachReceiver, detachFilter);
        }
    }

    public void addUsbDetachListener(Runnable listener) {
        if (listener != null) usbDetachListeners.addIfAbsent(listener);
    }

    public void removeUsbDetachListener(Runnable listener) {
        if (listener != null) usbDetachListeners.remove(listener);
    }

    public DiagnosticLog getDiagnosticLog() {
        return diagnosticLog;
    }

    public PtpTransport getPtpTransport() {
        return ptpTransport;
    }

    public BoundedDiskCache getThumbDiskCache() {
        return thumbDiskCache;
    }

    public BoundedDiskCache getPreviewDiskCache() {
        return previewDiskCache;
    }

    public ThumbnailLoader getThumbnailLoader() {
        return thumbnailLoader;
    }

    public MediaStoreExporter getMediaStoreExporter() {
        return mediaStoreExporter;
    }

    public ImportedGalleryRepository getImportedGalleryRepository() {
        return importedGalleryRepository;
    }

    public CameraItem.Snapshot getCurrentSnapshot() {
        return currentSnapshot;
    }

    public void setCurrentSnapshot(CameraItem.Snapshot snapshot) {
        this.currentSnapshot = snapshot;
    }

    public java.util.List<CameraItem.GalleryEntry> getActiveGalleryEntries() {
        return activeGalleryEntries;
    }

    public void setActiveGalleryEntries(java.util.List<CameraItem.GalleryEntry> entries) {
        this.activeGalleryEntries = entries != null
                ? java.util.Collections.unmodifiableList(new java.util.ArrayList<>(entries))
                : java.util.Collections.emptyList();
    }
}
