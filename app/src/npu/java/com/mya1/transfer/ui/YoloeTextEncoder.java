package com.mya1.transfer.ui;

import android.content.Context;
import android.util.Log;
import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;
import java.io.FileInputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.IntBuffer;
import java.nio.channels.FileChannel;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Lazy-loaded on-device MobileCLIP2-B + per-scale YOLOE reprta text encoder.
 * Shares one MobileCLIP2-B encoder across YOLOE-26s / YOLOE-26l (~86 MB once)
 * and runs a tiny FP32 reprta projection (~1 MB) per model scale.
 * Falls back cleanly to monolithic yoloe26s_text.onnx if split assets are absent.
 */
final class YoloeTextEncoder {
    static final int EMBED_DIM = 512;
    static final String DEFAULT_PROMPTS = "bus, person, glasses, sneakers, car, helmet, wheel";

    private static YoloeTextEncoder instance;

    private final Context appContext;
    private final ClipBpe tokenizer;
    private final OrtEnvironment env;
    private final OrtSession.SessionOptions opts;
    private final OrtSession clipSession;
    private final boolean splitMode;
    private final IntBuffer tokenBuf;
    private final OnnxTensor tokenTensor;
    private final Map<String, OnnxTensor> clipInputs;
    private final FloatBuffer clipEmbBuf;
    private final OnnxTensor clipEmbTensor;
    private final Map<String, OnnxTensor> reprtaInputs;
    private final Map<String, OrtSession> reprtaSessions = new HashMap<>();
    private final ConcurrentHashMap<String, float[]> clipCache = new ConcurrentHashMap<>();
    private final ConcurrentHashMap<String, float[]> tpeCache = new ConcurrentHashMap<>();

    static synchronized YoloeTextEncoder get(Context context) throws Exception {
        if (instance == null) {
            instance = new YoloeTextEncoder(context.getApplicationContext());
        }
        return instance;
    }

    private YoloeTextEncoder(Context context) throws Exception {
        long t0 = System.nanoTime();
        appContext = context.getApplicationContext();
        tokenizer = ClipBpe.fromAssets(appContext);
        env = OrtEnvironment.getEnvironment();
        opts = new OrtSession.SessionOptions();
        opts.setIntraOpNumThreads(4);
        opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);

        boolean hasSplit = hasAsset(appContext, "yoloe_clip_text.onnx");
        splitMode = hasSplit;
        String baseAsset = hasSplit ? "yoloe_clip_text.onnx" : "yoloe26s_text.onnx";
        clipSession = loadSession(baseAsset);

        tokenBuf = ByteBuffer.allocateDirect(ClipBpe.CONTEXT_LENGTH * 4)
                .order(ByteOrder.nativeOrder()).asIntBuffer();
        tokenTensor = OnnxTensor.createTensor(env, tokenBuf, new long[]{1, ClipBpe.CONTEXT_LENGTH});
        clipInputs = Collections.singletonMap("tokens", tokenTensor);

        clipEmbBuf = ByteBuffer.allocateDirect(EMBED_DIM * 4)
                .order(ByteOrder.nativeOrder()).asFloatBuffer();
        clipEmbTensor = OnnxTensor.createTensor(env, clipEmbBuf, new long[]{1, EMBED_DIM});
        reprtaInputs = Collections.singletonMap("clip_emb", clipEmbTensor);

        Log.i("MyA1-NPU", String.format(Locale.US,
                "YOLOE text encoder (%s) ready in %.1f ms",
                baseAsset, (System.nanoTime() - t0) / 1e6));
    }

    private static boolean hasAsset(Context ctx, String name) {
        try (var ignored = ctx.getAssets().openFd(name)) {
            return true;
        } catch (IOException e) {
            return false;
        }
    }

    private OrtSession loadSession(String assetName) throws Exception {
        try (var asset = appContext.getAssets().openFd(assetName);
             var stream = new FileInputStream(asset.getFileDescriptor())) {
            var mapped = stream.getChannel().map(FileChannel.MapMode.READ_ONLY,
                    asset.getStartOffset(), asset.getLength());
            return env.createSession(mapped, opts);
        }
    }

    private OrtSession getReprtaSession(String variant) throws Exception {
        OrtSession sess = reprtaSessions.get(variant);
        if (sess == null) {
            String assetName = variant + "_reprta.onnx";
            long t0 = System.nanoTime();
            sess = loadSession(assetName);
            reprtaSessions.put(variant, sess);
            Log.i("MyA1-NPU", String.format(Locale.US,
                    "Loaded %s in %.1f ms", assetName, (System.nanoTime() - t0) / 1e6));
        }
        return sess;
    }

    /** Encodes 1..16 dynamic prompts into a [1, 16, 512] direct FloatBuffer (zero-padded). */
    synchronized double encodeInto(String variant, List<String> prompts, FloatBuffer target) throws Exception {
        long t0 = System.nanoTime();
        String keyPrefix = (variant == null || variant.isEmpty()) ? "yoloe26l" : variant;
        int n = Math.min(prompts.size(), ClipBpe.MAX_PROMPTS);
        int encodedNew = 0;
        target.clear();
        for (int i = 0; i < n; i++) {
            String key = prompts.get(i).trim().toLowerCase(Locale.ROOT);
            String fullKey = keyPrefix + "\0" + key;
            float[] vec = tpeCache.get(fullKey);
            if (vec == null) {
                vec = encodeOne(keyPrefix, key);
                tpeCache.put(fullKey, vec);
                encodedNew++;
            }
            target.position(i * EMBED_DIM);
            target.put(vec, 0, EMBED_DIM);
        }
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
                    "Encoded %d new prompts for %s (%d total) in %.1f ms: %s",
                    encodedNew, keyPrefix, n, ms, prompts));
        }
        return ms;
    }

    synchronized double encodeInto(List<String> prompts, FloatBuffer target) throws Exception {
        return encodeInto("yoloe26l", prompts, target);
    }

    private float[] encodeOne(String variant, String text) throws Exception {
        float[] clipVec = clipCache.get(text);
        if (clipVec == null) {
            int[] ids = tokenizer.tokenize(text);
            tokenBuf.clear();
            tokenBuf.put(ids);
            tokenBuf.rewind();
            try (OrtSession.Result res = clipSession.run(clipInputs)) {
                float[][] out = (float[][]) res.get(0).getValue();
                clipVec = new float[EMBED_DIM];
                System.arraycopy(out[0], 0, clipVec, 0, EMBED_DIM);
            }
            clipCache.put(text, clipVec);
        }
        if (!splitMode) {
            return clipVec;
        }
        OrtSession reprta = getReprtaSession(variant);
        clipEmbBuf.clear();
        clipEmbBuf.put(clipVec);
        clipEmbBuf.rewind();
        try (OrtSession.Result res = reprta.run(reprtaInputs)) {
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
