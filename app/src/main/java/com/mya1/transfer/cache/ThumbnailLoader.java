package com.mya1.transfer.cache;

import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.os.Handler;
import android.os.Looper;
import android.util.LruCache;
import android.widget.ImageView;

import com.mya1.transfer.ptp.DiagnosticLog;
import com.mya1.transfer.ptp.PtpTransport;

import java.lang.ref.WeakReference;
import java.util.ArrayDeque;
import java.util.HashMap;
import java.util.Iterator;
import java.util.Map;

/**
 * 3-tier USB thumbnail pipeline:
 * 1. In-memory LruCache (24 MiB) for zero-jank grid scrolling.
 * 2. 48 MiB BoundedDiskCache persisted across USB reconnects.
 * 3. Single-threaded LIFO USB GetThumb fetcher with:
 *    - Offscreen cancellation (cancels pending requests when RecyclerView recycles a cell).
 *    - RAW+HEIF shared thumbnail deduplication (one key + one USB fetch per shot).
 *    - Foreground pause/resume so batch exports and fullscreen loads get 100% USB bandwidth.
 */
public final class ThumbnailLoader {
    private static final int TARGET_THUMB_MAX_EDGE = 480;

    private final PtpTransport transport;
    private final BoundedDiskCache diskCache;
    private final DiagnosticLog log;
    private final Handler mainHandler = new Handler(Looper.getMainLooper());

    private final LruCache<String, Bitmap> memoryCache;
    private final Object queueLock = new Object();
    private final ArrayDeque<FetchTask> lifoQueue = new ArrayDeque<>();
    private final Map<String, FetchTask> pendingByKey = new HashMap<>();
    private final Map<Integer, String> viewIdToKey = new HashMap<>();

    private boolean paused = false;
    private volatile boolean running = true;
    private final Thread workerThread;

    public ThumbnailLoader(
            PtpTransport transport,
            BoundedDiskCache diskCache,
            DiagnosticLog log) {
        this.transport = transport;
        this.diskCache = diskCache;
        this.log = log;

        int maxMemoryKb = (int) (Runtime.getRuntime().maxMemory() / 1024L);
        int cacheSizeKb = Math.min(24 * 1024, Math.max(8 * 1024, maxMemoryKb / 8));
        this.memoryCache = new LruCache<String, Bitmap>(cacheSizeKb) {
            @Override
            protected int sizeOf(String key, Bitmap bitmap) {
                return bitmap.getByteCount() / 1024;
            }
        };

        this.workerThread = new Thread(this::workerLoop, "MyA1-ThumbLIFO");
        this.workerThread.setDaemon(true);
        this.workerThread.start();
    }

    public Bitmap getFromMemory(String sharedKey) {
        return memoryCache.get(sharedKey);
    }

    /** Synchronous disk+memory lookup for instant placeholder in PhotoViewerActivity. */
    public Bitmap getCachedBitmapSync(String sharedKey) {
        Bitmap mem = memoryCache.get(sharedKey);
        if (mem != null) return mem;
        byte[] bytes = diskCache.getBytes(sharedKey);
        if (bytes == null) return null;
        Bitmap decoded = decodeSampled(bytes, TARGET_THUMB_MAX_EDGE);
        if (decoded != null) {
            memoryCache.put(sharedKey, decoded);
        }
        return decoded;
    }

    /**
     * Bind a camera thumbnail into an ImageView.
     * Pushes to the HEAD of the LIFO queue so currently visible photos load first.
     */
    public void loadInto(ImageView imageView, String sharedKey, com.mya1.transfer.ptp.CameraItem.Photo thumbSource) {
        int viewToken = System.identityHashCode(imageView);
        cancelForView(imageView);

        imageView.setTag(sharedKey);

        Bitmap cached = memoryCache.get(sharedKey);
        if (cached != null) {
            imageView.setImageBitmap(cached);
            return;
        }

        imageView.setImageDrawable(null);

        synchronized (queueLock) {
            viewIdToKey.put(viewToken, sharedKey);
            FetchTask existing = pendingByKey.get(sharedKey);
            if (existing != null) {
                // Deduplicate in-flight/queued RAW+HEIF request & promote to LIFO head
                existing.targets.put(viewToken, new WeakReference<>(imageView));
                lifoQueue.remove(existing);
                lifoQueue.addFirst(existing);
            } else {
                FetchTask task = new FetchTask(sharedKey, thumbSource);
                task.targets.put(viewToken, new WeakReference<>(imageView));
                pendingByKey.put(sharedKey, task);
                lifoQueue.addFirst(task);
            }
            queueLock.notifyAll();
        }
    }

    /** Immediately cancel pending offscreen thumbnail request when RecyclerView recycles a cell. */
    public void cancelForView(ImageView imageView) {
        int viewToken = System.identityHashCode(imageView);
        synchronized (queueLock) {
            String previousKey = viewIdToKey.remove(viewToken);
            if (previousKey == null) return;
            FetchTask task = pendingByKey.get(previousKey);
            if (task != null) {
                task.targets.remove(viewToken);
                if (task.targets.isEmpty()) {
                    lifoQueue.remove(task);
                    pendingByKey.remove(previousKey);
                }
            }
        }
    }

    /** Pause background USB thumbnail fetching during foreground exports or full-res preview. */
    public void setPaused(boolean paused) {
        synchronized (queueLock) {
            this.paused = paused;
            if (!paused) {
                queueLock.notifyAll();
            }
        }
    }

    public void clearPendingQueue() {
        synchronized (queueLock) {
            lifoQueue.clear();
            pendingByKey.clear();
            viewIdToKey.clear();
        }
    }

    public void clearAllCaches() {
        clearPendingQueue();
        memoryCache.evictAll();
        diskCache.clear();
    }

    public BoundedDiskCache getDiskCache() {
        return diskCache;
    }

    private void workerLoop() {
        while (running) {
            FetchTask task;
            synchronized (queueLock) {
                while (running && (paused || lifoQueue.isEmpty())) {
                    try {
                        queueLock.wait();
                    } catch (InterruptedException ignored) {
                    }
                }
                if (!running) return;
                task = lifoQueue.pollFirst();
                if (task == null) continue;
                pendingByKey.remove(task.sharedKey);
                if (!hasLiveTarget(task)) {
                    continue;
                }
            }

            try {
                Bitmap bitmap = fetchOrDecode(task);
                if (bitmap != null) {
                    memoryCache.put(task.sharedKey, bitmap);
                    deliverToTargets(task, bitmap);
                }
            } catch (Exception err) {
                log.warn("thumb", "缩略图拉取失败 " + task.photo.filename + ": " + err.getMessage());
            }
        }
    }

    private Bitmap fetchOrDecode(FetchTask task) throws Exception {
        byte[] diskBytes = diskCache.getBytes(task.sharedKey);
        if (diskBytes != null) {
            Bitmap fromDisk = decodeSampled(diskBytes, TARGET_THUMB_MAX_EDGE);
            if (fromDisk != null) return fromDisk;
        }
        if (!transport.isConnected()) {
            return null;
        }
        byte[] thumbBytes = transport.getThumbnail(task.photo);
        if (thumbBytes == null || thumbBytes.length == 0) {
            return null;
        }
        diskCache.putBytes(task.sharedKey, thumbBytes);
        return decodeSampled(thumbBytes, TARGET_THUMB_MAX_EDGE);
    }

    private void deliverToTargets(FetchTask task, Bitmap bitmap) {
        mainHandler.post(() -> {
            synchronized (queueLock) {
                Iterator<Map.Entry<Integer, WeakReference<ImageView>>> it =
                        task.targets.entrySet().iterator();
                while (it.hasNext()) {
                    Map.Entry<Integer, WeakReference<ImageView>> entry = it.next();
                    viewIdToKey.remove(entry.getKey());
                    ImageView iv = entry.getValue().get();
                    if (iv != null && task.sharedKey.equals(iv.getTag())) {
                        iv.setImageBitmap(bitmap);
                    }
                    it.remove();
                }
            }
        });
    }

    private boolean hasLiveTarget(FetchTask task) {
        for (WeakReference<ImageView> ref : task.targets.values()) {
            ImageView iv = ref.get();
            if (iv != null && task.sharedKey.equals(iv.getTag())) {
                return true;
            }
        }
        return false;
    }

    public static Bitmap decodeSampled(byte[] bytes, int maxEdge) {
        BitmapFactory.Options bounds = new BitmapFactory.Options();
        bounds.inJustDecodeBounds = true;
        BitmapFactory.decodeByteArray(bytes, 0, bytes.length, bounds);
        if (bounds.outWidth <= 0 || bounds.outHeight <= 0) return null;

        int sample = 1;
        int longest = Math.max(bounds.outWidth, bounds.outHeight);
        while (longest / sample > maxEdge * 2) {
            sample *= 2;
        }
        BitmapFactory.Options opts = new BitmapFactory.Options();
        opts.inSampleSize = sample;
        Bitmap bmp = BitmapFactory.decodeByteArray(bytes, 0, bytes.length, opts);
        if (bmp == null) return null;
        return stripSonyLetterbox(fixSonyHifThumbnail(bmp, bytes));
    }

    // On affected decoders both Sony SHIF previews include encoded block padding.
    // Inspect only the known padding bands, never crop an arbitrary dark scene.
    public static Bitmap fixSonyHifThumbnail(Bitmap bmp, byte[] encoded) {
        if (bmp == null || !SonyThumbPadding.isSonyHif(encoded)) return bmp;
        int w = bmp.getWidth(), h = bmp.getHeight();
        int contentW, contentH;
        if (w == 320 && h == 212) {
            int[] tail = new int[320 * 37];
            bmp.getPixels(tail, 0, 320, 0, 175, 320, 37);
            if (!SonyThumbPadding.hasPadding(tail)) return bmp;
            contentW = 320;
            contentH = 176;
        } else if (w == 1616 && h == 1080) {
            // Sample columns at the right edge, excluding the bottom padding.
            int[] columns = new int[48 * 128];
            for (int col = 0; col < 48; col++) {
                bmp.getPixels(columns, col * 128, 1, 1568 + col, 476, 1, 128);
            }
            if (!SonyThumbPadding.hasBand(columns, 128)) return bmp;
            contentW = 1569;
            contentH = 1072;
        } else {
            return bmp;
        }
        Bitmap content = Bitmap.createBitmap(bmp, 0, 0, contentW, contentH);
        return Bitmap.createScaledBitmap(content, w, Math.round(w * 2f / 3f), true);
    }

    /**
     * Sony cameras embed 3:2 thumbnails inside 160x120 (4:3) JPEGs with black letterbox bars
     * at top and bottom (~7px each). Trimming pure black bars makes grid thumbnails clean 3:2
     * and eliminates the aspect-ratio jump when opening fullscreen 3:2 photos.
     */
    private static Bitmap stripSonyLetterbox(Bitmap bmp) {
        int w = bmp.getWidth();
        int h = bmp.getHeight();
        if (w == 160 && h == 120) {
            int topBar = 0;
            while (topBar < 14 && isDarkRow(bmp, topBar, w)) topBar++;
            int bottomBar = 0;
            while (bottomBar < 14 && isDarkRow(bmp, h - 1 - bottomBar, w)) bottomBar++;
            if (topBar >= 5 && bottomBar >= 5) {
                int cropY = Math.min(topBar, bottomBar);
                int cropH = h - cropY * 2;
                if (cropH >= 96) {
                    return Bitmap.createBitmap(bmp, 0, cropY, w, cropH);
                }
            }
        }
        return bmp;
    }

    private static boolean isDarkRow(Bitmap bmp, int y, int width) {
        int step = Math.max(1, width / 16);
        for (int x = step; x < width - step; x += step) {
            int px = bmp.getPixel(x, y);
            int r = (px >> 16) & 0xFF;
            int g = (px >> 8) & 0xFF;
            int b = px & 0xFF;
            if (r > 14 || g > 14 || b > 14) return false;
        }
        return true;
    }

    private static final class FetchTask {
        final String sharedKey;
        final com.mya1.transfer.ptp.CameraItem.Photo photo;
        final Map<Integer, WeakReference<ImageView>> targets = new HashMap<>(2);

        FetchTask(String sharedKey, com.mya1.transfer.ptp.CameraItem.Photo photo) {
            this.sharedKey = sharedKey;
            this.photo = photo;
        }
    }
}
