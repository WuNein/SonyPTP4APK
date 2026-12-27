package com.mya1.transfer.cache;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;

import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

import java.io.File;

public final class BoundedDiskCacheTest {

    @Rule
    public TemporaryFolder tmp = new TemporaryFolder();

    @Test
    public void evictsLeastRecentlyUsedWhenOverLimit() throws Exception {
        File dir = tmp.newFolder("thumbs");
        // Minimum enforced limit is 1 MiB
        BoundedDiskCache cache = new BoundedDiskCache(dir, 1024L * 1024L);

        byte[] blockA = new byte[400 * 1024];
        byte[] blockB = new byte[400 * 1024];
        byte[] blockC = new byte[400 * 1024];
        blockA[0] = 1;
        blockB[0] = 2;
        blockC[0] = 3;

        cache.putBytes("shot_a", blockA);
        cache.putBytes("shot_b", blockB);

        // Touch shot_a so shot_b becomes the least-recently-used entry
        byte[] hitA = cache.getBytes("shot_a");
        assertNotNull(hitA);
        assertEquals(1, hitA[0]);

        // Inserting shot_c pushes total to 1200 KiB > 1024 KiB -> shot_b should be evicted
        cache.putBytes("shot_c", blockC);

        assertTrue(cache.getCurrentBytes() <= 1024L * 1024L);
        assertNull(cache.getBytes("shot_b"));
        assertArrayEquals(blockA, cache.getBytes("shot_a"));
        assertArrayEquals(blockC, cache.getBytes("shot_c"));
        assertTrue(cache.getEvictionCount() >= 1);
    }
}
