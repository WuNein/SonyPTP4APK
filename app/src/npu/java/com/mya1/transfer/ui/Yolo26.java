package com.mya1.transfer.ui;

import android.content.Context;
import android.graphics.*;
import android.system.Os;
import android.util.Log;
import java.nio.channels.FileChannel;
import java.nio.*;
import java.util.*;
import ai.onnxruntime.*;

final class Yolo26 implements AutoCloseable {
    record Result(List<Tracks.Mark> marks, double inferenceMs, int width, int height, String[] labels) {
        Result(List<Tracks.Mark> marks, double inferenceMs, int width, int height) {
            this(marks, inferenceMs, width, height, null);
        }
    }
    record Detection(List<Tracks.Box> boxes, double inferenceMs, int width, int height, String[] labels) {
        Result track(Tracks tracker, long timestamp) {
            return new Result(tracker.update(boxes, timestamp), inferenceMs, width, height, labels);
        }
    }

    private int count;
    private long pre, run, post;
    private final Tracks tracks;
    private final boolean openVocab;
    private final String reprtaVariant;
    private final int totalClasses;
    private final int iw, ih;
    private final Bitmap scaled;
    private final Canvas canvas;
    private final Paint filter = new Paint(Paint.FILTER_BITMAP_FLAG);
    static { System.loadLibrary("mya1yolo"); }
    static native boolean liveAffinity(boolean enable);
    private static native long startHelper();
    private static native void stopHelper(long handle);
    private long helper;
    private static native boolean resize(Bitmap image, ByteBuffer input, long helper, boolean bytes,
                                         int iw, int ih, float sw, float sh);
    private static native int filterHead(FloatBuffer output, FloatBuffer candidates, float threshold);
    private static native int filterHeadN(FloatBuffer output, FloatBuffer candidates, float threshold,
                                          int totalClasses, int activeClasses);
    private static FloatBuffer allocate(int n) {
        return ByteBuffer.allocateDirect(n * 4).order(ByteOrder.nativeOrder()).asFloatBuffer();
    }

    private final Context appContext;
    private final ByteBuffer rgb;
    private final boolean bytes;
    private final FloatBuffer head;
    private final FloatBuffer candidates;
    private final OnnxTensor output;
    private final OrtSession.SessionOptions opts;
    private final OrtSession session;
    private final Map<String, OnnxTensor> inputs, outputs;
    private final OnnxTensor input;
    private final FloatBuffer tpeBuf;
    private final OnnxTensor tpeTensor;
    private List<String> currentPrompts = List.of();
    private String[] activeLabels;
    private int activeClasses;
    private double lastEncodeMs;

    Yolo26(Context context, String file) throws Exception {
        appContext = context.getApplicationContext();
        reprtaVariant = "yoloe26l";

        String dir = context.getApplicationInfo().nativeLibraryDir;
        Os.setenv("ADSP_LIBRARY_PATH", dir + ";/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp", true);
        OrtEnvironment env = OrtEnvironment.getEnvironment();
        opts = new OrtSession.SessionOptions();
        OrtSession created = null;
        try (var asset = context.getAssets().openFd(file);
             var stream = new java.io.FileInputStream(asset.getFileDescriptor())) {
            opts.addConfigEntry("session.disable_cpu_ep_fallback", "1");
            HashMap<String, String> qnn = new HashMap<>();
            qnn.put("backend_path", dir + "/libQnnHtp.so");
            boolean burst = file.startsWith("yoloe") || file.equals("head_s.onnx")
                    || file.contains("_960");
            qnn.put("htp_performance_mode", burst ? "burst" : "sustained_high_performance");
            opts.addQnn(qnn);
            // Read the uncompressed APK entry directly, avoiding a model-sized Java copy.
            var model = stream.getChannel().map(FileChannel.MapMode.READ_ONLY,
                    asset.getStartOffset(), asset.getLength());
            session = created = env.createSession(model, opts);

            TensorInfo imgInfo = (TensorInfo) session.getInputInfo().get("images").getInfo();
            long[] inShape = imgInfo.getShape();
            ih = (int) inShape[1];
            iw = (int) inShape[2];
            bytes = imgInfo.type == OnnxJavaType.UINT8;

            openVocab = session.getInputInfo().containsKey("tpe");
            TensorInfo outInfo = (TensorInfo) session.getOutputInfo().get("output0").getInfo();
            long[] outShape = outInfo.getShape();
            totalClasses = (int) outShape[1] - 4;
            int anchors = (int) outShape[2];

            tracks = new Tracks(openVocab ? .28f : .4f);
            head = allocate((4 + totalClasses) * anchors);
            candidates = allocate(6 * anchors);
            scaled = Bitmap.createBitmap(iw, ih, Bitmap.Config.ARGB_8888);
            canvas = new Canvas(scaled);

            output = OnnxTensor.createTensor(env, head, new long[]{1, 4 + totalClasses, anchors});
            rgb = ByteBuffer.allocateDirect(iw * ih * 3 * (bytes ? 1 : 4)).order(ByteOrder.nativeOrder());
            input = OnnxTensor.createTensor(env, rgb, new long[]{1, ih, iw, 3},
                    bytes ? OnnxJavaType.UINT8 : OnnxJavaType.FLOAT);
            if (openVocab) {
                tpeBuf = allocate(ClipBpe.MAX_PROMPTS * YoloeTextEncoder.EMBED_DIM);
                tpeTensor = OnnxTensor.createTensor(env, tpeBuf,
                        new long[]{1, ClipBpe.MAX_PROMPTS, YoloeTextEncoder.EMBED_DIM});
                Map<String, OnnxTensor> inMap = new HashMap<>(2);
                inMap.put("images", input);
                inMap.put("tpe", tpeTensor);
                inputs = Collections.unmodifiableMap(inMap);
                syncPrompts(YoloeTextEncoder.loadSavedPrompts(appContext));
            } else {
                tpeBuf = null;
                tpeTensor = null;
                inputs = Collections.singletonMap("images", input);
            }
            outputs = Collections.singletonMap("output0", output);
            helper = startHelper();
            Log.i("MyA1-NPU", String.format(Locale.US,
                    "Loaded %s: %dx%d %s classes=%d anchors=%d openVocab=%b",
                    file, iw, ih, bytes ? "UINT8" : "FLOAT", totalClasses, anchors, openVocab));
        } catch (Exception | LinkageError e) {
            if (created != null) created.close();
            opts.close();
            throw e;
        }
    }

    boolean isOpenVocab() { return openVocab; }
    double lastEncodeMs() { return lastEncodeMs; }
    String[] activeLabels() { return activeLabels; }

    /** Re-encodes prompts only when the prompt list actually changes. Call on the inference thread. */
    boolean syncPrompts(List<String> prompts) throws Exception {
        if (!openVocab || prompts == null || prompts.isEmpty()) return false;
        if (prompts.equals(currentPrompts)) return false;
        lastEncodeMs = YoloeTextEncoder.get(appContext).encodeInto(reprtaVariant, prompts, tpeBuf);
        currentPrompts = new ArrayList<>(prompts);
        activeClasses = Math.min(prompts.size(), ClipBpe.MAX_PROMPTS);
        activeLabels = currentPrompts.subList(0, activeClasses).toArray(new String[0]);
        tracks.reset();
        return true;
    }

    Result detect(Bitmap src, long timestamp) throws Exception {
        return infer(src, () -> false).track(tracks, timestamp);
    }

    // Does not touch the tracker. The returned boxes own their values.
    Detection infer(Bitmap src, java.util.function.BooleanSupplier obsolete) throws Exception {
        if (openVocab) {
            syncPrompts(YoloeTextEncoder.loadSavedPrompts(appContext));
        }
        long begin = System.nanoTime();
        int w = src.getWidth(), h = src.getHeight();
        float scale = Math.min((float) iw / w, (float) ih / h);
        float sw = w * scale, sh = h * scale;
        boolean direct = resize(src, rgb, helper, bytes, iw, ih, sw, sh);
        if (!direct) {
            canvas.drawColor(Color.rgb(114, 114, 114));
            canvas.drawBitmap(src, null,
                    new RectF((iw - sw) / 2, (ih - sh) / 2, (iw + sw) / 2, (ih + sh) / 2), filter);
            if (!resize(scaled, rgb, helper, bytes, iw, ih, iw, ih))
                throw new IllegalStateException("无法读取 RGBA 位图");
        }
        if (obsolete.getAsBoolean()) return null;
        long start = System.nanoTime();
        try (OrtSession.Result out = session.run(inputs, Collections.emptySet(), outputs)) {
            double ms = (System.nanoTime() - start) / 1e6;
            if (obsolete.getAsBoolean()) return null;
            int n = openVocab
                    ? filterHeadN(head, candidates, .18f, totalClasses, activeClasses)
                    : filterHead(head, candidates, .18f);
            if (n < 0) throw new IllegalStateException("无效的输出缓冲区");
            Detection result = new Detection(Tracks.decode(candidates, n, sw, sh, iw, ih), ms, w, h, activeLabels);
            if (++count > 8) {
                pre += start - begin;
                run += (long) (ms * 1e6);
                post += System.nanoTime() - start - (long) (ms * 1e6);
                if (count == 128) {
                    Log.i("MyA1-NPU", "mean pre/run/post ms: "
                            + pre / 120e6 + " " + run / 120e6 + " " + post / 120e6);
                }
            }
            return result;
        }
    }

    public void close() throws OrtException {
        stopHelper(helper);
        helper = 0;
        input.close();
        if (tpeTensor != null) tpeTensor.close();
        output.close();
        try { session.close(); } finally { opts.close(); }
    }
}
