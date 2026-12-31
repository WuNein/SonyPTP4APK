package com.mya1.transfer.ui;

import android.content.Context;
import android.util.Log;
import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;
import java.io.FileInputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.IntBuffer;
import java.nio.channels.FileChannel;
import java.util.Collections;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Lazy-loaded on-device MobileCLIP2-B + YOLOE reprta text encoder.
 * Runs on Oryon CPU only when the user adds/edits custom prompts and caches embeddings in RAM.
 */
final class YoloeTextEncoder {
    static final int EMBED_DIM = 512;
    static final String DEFAULT_PROMPTS = "bus, person, glasses, sneakers, car, helmet, wheel";

    private static YoloeTextEncoder instance;

    private final ClipBpe tokenizer;
    private final OrtEnvironment env;
    private final OrtSession.SessionOptions opts;
    private final OrtSession session;
    private final IntBuffer tokenBuf;
    private final OnnxTensor tokenTensor;
    private final Map<String, OnnxTensor> inputs;
    private final ConcurrentHashMap<String, float[]> cache = new ConcurrentHashMap<>();

    static synchronized YoloeTextEncoder get(Context context) throws Exception {
        if (instance == null) {
            instance = new YoloeTextEncoder(context.getApplicationContext());
        }
        return instance;
    }

    private YoloeTextEncoder(Context context) throws Exception {
        long t0 = System.nanoTime();
        tokenizer = ClipBpe.fromAssets(context);
        env = OrtEnvironment.getEnvironment();
        opts = new OrtSession.SessionOptions();
        opts.setIntraOpNumThreads(4);
        opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
        try (var asset = context.getAssets().openFd("yoloe26s_text.onnx");
             var stream = new FileInputStream(asset.getFileDescriptor())) {
            var mapped = stream.getChannel().map(FileChannel.MapMode.READ_ONLY,
                    asset.getStartOffset(), asset.getLength());
            session = env.createSession(mapped, opts);
        }
        tokenBuf = ByteBuffer.allocateDirect(ClipBpe.CONTEXT_LENGTH * 4)
                .order(ByteOrder.nativeOrder()).asIntBuffer();
        tokenTensor = OnnxTensor.createTensor(env, tokenBuf, new long[]{1, ClipBpe.CONTEXT_LENGTH});
        inputs = Collections.singletonMap("tokens", tokenTensor);
        Log.i("MyA1-NPU", String.format(Locale.US,
                "YOLOE text encoder ready in %.1f ms", (System.nanoTime() - t0) / 1e6));
    }

    /** Encodes 1..16 dynamic prompts into a [1, 16, 512] direct FloatBuffer (zero-padded). */
    synchronized double encodeInto(List<String> prompts, FloatBuffer target) throws Exception {
        long t0 = System.nanoTime();
        int n = Math.min(prompts.size(), ClipBpe.MAX_PROMPTS);
        int encodedNew = 0;
        target.clear();
        for (int i = 0; i < n; i++) {
            String key = prompts.get(i).trim().toLowerCase(Locale.ROOT);
            float[] vec = cache.get(key);
            if (vec == null) {
                vec = encodeOne(key);
                cache.put(key, vec);
                encodedNew++;
            }
            target.position(i * EMBED_DIM);
            target.put(vec, 0, EMBED_DIM);
        }
        // Zero-pad unused slots so contrastive dot product produces sigmoid(-14.86) ≈ 0
        int usedFloats = n * EMBED_DIM;
        int totalFloats = ClipBpe.MAX_PROMPTS * EMBED_DIM;
        target.position(usedFloats);
        for (int i = usedFloats; i < totalFloats; i++) {
            target.put(0f);
        }
        target.rewind();
        double ms = (System.nanoTime() - t0) / 1e6;
        if (encodedNew > 0) {
            Log.i("MyA1-NPU", String.format(Locale.US,
                    "Encoded %d new prompts (%d total) in %.1f ms: %s",
                    encodedNew, n, ms, prompts));
        }
        return ms;
    }

    private float[] encodeOne(String text) throws Exception {
        int[] ids = tokenizer.tokenize(text);
        tokenBuf.clear();
        tokenBuf.put(ids);
        tokenBuf.rewind();
        try (OrtSession.Result res = session.run(inputs)) {
            float[][] out = (float[][]) res.get(0).getValue();
            float[] vec = new float[EMBED_DIM];
            System.arraycopy(out[0], 0, vec, 0, EMBED_DIM);
            return vec;
        }
    }

    static List<String> loadSavedPrompts(Context context) {
        String raw = context.getSharedPreferences("npu", 0)
                .getString("yoloe_prompts", DEFAULT_PROMPTS);
        List<String> list = ClipBpe.parsePrompts(raw);
        return list.isEmpty() ? ClipBpe.parsePrompts(DEFAULT_PROMPTS) : list;
    }

    static void savePrompts(Context context, String raw) {
        List<String> parsed = ClipBpe.parsePrompts(raw);
        String clean = parsed.isEmpty() ? DEFAULT_PROMPTS : String.join(", ", parsed);
        context.getSharedPreferences("npu", 0).edit().putString("yoloe_prompts", clean).apply();
    }
}
