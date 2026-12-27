package com.mya1.transfer.cache;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * Clean-room bounded LRU disk cache with strict byte ceiling (e.g. 48 MiB for USB thumbnails).
 * Writes atomically via temporary files and evicts least-recently-used entries whenever
 * total size exceeds maxBytes.
 */
public final class BoundedDiskCache {
    public static final long THUMB_CACHE_MAX_BYTES = 48L * 1024L * 1024L;   // 48 MiB
    public static final long PREVIEW_CACHE_MAX_BYTES = 160L * 1024L * 1024L; // 160 MiB

    private final File directory;
    private final long maxBytes;
    private final LinkedHashMap<String, Long> entries = new LinkedHashMap<>(64, 0.75f, true);
    private long currentBytes = 0L;
    private long hitCount = 0L;
    private long missCount = 0L;
    private long evictionCount = 0L;

    public BoundedDiskCache(File directory, long maxBytes) {
        this.directory = directory;
        this.maxBytes = Math.max(1024L * 1024L, maxBytes);
        if (!directory.exists()) {
            //noinspection ResultOfMethodCallIgnored
            directory.mkdirs();
        }
        rebuildIndex();
    }

    private synchronized void rebuildIndex() {
        entries.clear();
        currentBytes = 0L;
        File[] files = directory.listFiles();
        if (files == null) return;
        List<File> valid = new ArrayList<>();
        for (File file : files) {
            if (!file.isFile()) continue;
            if (file.getName().endsWith(".tmp")) {
                //noinspection ResultOfMethodCallIgnored
                file.delete();
                continue;
            }
            valid.add(file);
        }
        // Oldest modified first so LRU order matches lastModified
        valid.sort(Comparator.comparingLong(File::lastModified));
        for (File file : valid) {
            long len = file.length();
            entries.put(file.getName(), len);
            currentBytes += len;
        }
        trimToLimit();
    }

    public synchronized byte[] getBytes(String key) {
        String name = fileNameForKey(key);
        File file = new File(directory, name);
        if (!file.isFile()) {
            entries.remove(name);
            missCount++;
            return null;
        }
        try (FileInputStream fis = new FileInputStream(file);
             ByteArrayOutputStream baos = new ByteArrayOutputStream((int) Math.min(file.length(), 1024 * 1024))) {
            byte[] buf = new byte[16 * 1024];
            int n;
            while ((n = fis.read(buf)) > 0) {
                baos.write(buf, 0, n);
            }
            // Touch LRU order
            entries.get(name);
            //noinspection ResultOfMethodCallIgnored
            file.setLastModified(System.currentTimeMillis());
            hitCount++;
            return baos.toByteArray();
        } catch (IOException ignored) {
            missCount++;
            return null;
        }
    }

    /** Returns an existing cached file (for FileProvider / ImageDecoder) or null on miss. */
    public synchronized File getFile(String key, String extension) {
        String name = fileNameForKey(key) + sanitizeExtension(extension);
        File file = new File(directory, name);
        if (!file.isFile() || file.length() <= 0) {
            entries.remove(name);
            missCount++;
            return null;
        }
        entries.get(name);
        //noinspection ResultOfMethodCallIgnored
        file.setLastModified(System.currentTimeMillis());
        hitCount++;
        return file;
    }

    public synchronized void putBytes(String key, byte[] data) {
        if (data == null || data.length == 0 || data.length > maxBytes) return;
        String name = fileNameForKey(key);
        File target = new File(directory, name);
        File tmp = new File(directory, name + ".tmp");
        try (FileOutputStream fos = new FileOutputStream(tmp)) {
            fos.write(data);
            fos.flush();
        } catch (IOException ignored) {
            //noinspection ResultOfMethodCallIgnored
            tmp.delete();
            return;
        }
        commitTempFile(tmp, target, name, data.length);
    }

    public interface StreamWriter {
        void writeTo(OutputStream out) throws Exception;
    }

    /**
     * Streams content directly into a temp file and atomically commits it into the bounded cache.
     * Used for full-res HEIF/JPEG previews without holding large files in RAM.
     */
    public File putStreamFile(String key, String extension, StreamWriter writer) throws Exception {
        String name = fileNameForKey(key) + sanitizeExtension(extension);
        File target = new File(directory, name);
        File tmp = new File(directory, name + "." + System.nanoTime() + ".tmp");
        if (!directory.exists()) {
            //noinspection ResultOfMethodCallIgnored
            directory.mkdirs();
        }
        try {
            try (FileOutputStream fos = new FileOutputStream(tmp);
                 java.io.BufferedOutputStream bos = new java.io.BufferedOutputStream(fos, 512 * 1024)) {
                writer.writeTo(bos);
                bos.flush();
            }
            long len = tmp.length();
            if (len <= 0) {
                //noinspection ResultOfMethodCallIgnored
                tmp.delete();
                throw new IOException("写入缓存文件为空");
            }
            synchronized (this) {
                commitTempFile(tmp, target, name, len);
            }
            return target;
        } catch (Exception err) {
            //noinspection ResultOfMethodCallIgnored
            tmp.delete();
            throw err;
        }
    }

    private void commitTempFile(File tmp, File target, String name, long newLen) {
        Long oldLen = entries.remove(name);
        if (oldLen != null) {
            currentBytes = Math.max(0L, currentBytes - oldLen);
        }
        if (target.exists()) {
            //noinspection ResultOfMethodCallIgnored
            target.delete();
        }
        if (tmp.renameTo(target)) {
            entries.put(name, newLen);
            currentBytes += newLen;
            trimToLimit();
        } else {
            //noinspection ResultOfMethodCallIgnored
            tmp.delete();
        }
    }

    private void trimToLimit() {
        Iterator<Map.Entry<String, Long>> it = entries.entrySet().iterator();
        while (currentBytes > maxBytes && it.hasNext()) {
            Map.Entry<String, Long> oldest = it.next();
            File f = new File(directory, oldest.getKey());
            if (f.exists()) {
                //noinspection ResultOfMethodCallIgnored
                f.delete();
            }
            currentBytes = Math.max(0L, currentBytes - oldest.getValue());
            it.remove();
            evictionCount++;
        }
    }

    public synchronized void clear() {
        File[] files = directory.listFiles();
        if (files != null) {
            for (File f : files) {
                //noinspection ResultOfMethodCallIgnored
                f.delete();
            }
        }
        entries.clear();
        currentBytes = 0L;
    }

    public synchronized long getCurrentBytes() {
        return currentBytes;
    }

    public long getMaxBytes() {
        return maxBytes;
    }

    public synchronized int getEntryCount() {
        return entries.size();
    }

    public synchronized long getHitCount() {
        return hitCount;
    }

    public synchronized long getMissCount() {
        return missCount;
    }

    public synchronized long getEvictionCount() {
        return evictionCount;
    }

    public synchronized String summaryText() {
        long total = hitCount + missCount;
        int rate = total == 0 ? 0 : (int) ((hitCount * 100L) / total);
        return String.format(
                Locale.US,
                "%.1f / %.0f MiB · %d 条 · 命中率 %d%% (淘汰 %d)",
                currentBytes / (1024.0 * 1024.0),
                maxBytes / (1024.0 * 1024.0),
                entries.size(),
                rate,
                evictionCount);
    }

    private static String sanitizeExtension(String extension) {
        if (extension == null || extension.isEmpty()) return "";
        String cleaned = extension.startsWith(".") ? extension : "." + extension;
        return cleaned.replaceAll("[^a-zA-Z0-9.]", "").toLowerCase(Locale.ROOT);
    }

    static String fileNameForKey(String key) {
        try {
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            byte[] digest = md.digest(key.getBytes(StandardCharsets.UTF_8));
            StringBuilder sb = new StringBuilder(32);
            for (int i = 0; i < 16; i++) {
                sb.append(String.format(Locale.US, "%02x", digest[i] & 0xFF));
            }
            return sb.toString();
        } catch (NoSuchAlgorithmException e) {
            return Integer.toHexString(key.hashCode());
        }
    }
}
