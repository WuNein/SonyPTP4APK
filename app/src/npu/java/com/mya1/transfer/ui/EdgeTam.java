package com.mya1.transfer.ui;

import android.content.Context;
import android.graphics.Bitmap;
import android.system.Os;
import android.util.Log;
import ai.onnxruntime.OnnxJavaType;
import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import ai.onnxruntime.TensorInfo;
import java.io.FileInputStream;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.channels.FileChannel;
import java.util.Collections;
import java.util.HashMap;
import java.util.Locale;
import java.util.Map;

/**
 * On-device EdgeTAM (Meta 2025) HTP v79 video segmentation tracker combined with
 * SAMURAI (Kalman motion-aware memory + multi-mask selection) and DAM4SAM (dual memory).
 *
 * The bundled 768x512 model uses five attention slots and three mask candidates.
 */
final class EdgeTam implements AutoCloseable {
    interface AfSink {
        void onDecision(EdgeTamMemory.Decision decision, float objLogit, float boxW, float boxH);
    }
    interface SpotSink {
        boolean send(float x, float y, float width, float height);
    }

    record StepResult(
            FollowPoint.State state,
            boolean visible,
            boolean justReacquired,
            boolean emitAf,
            float afX,
            float afY,
            float filteredX,
            float filteredY,
            Tracks.Box box,
            Bitmap maskOverlay,
            int width,
            int height,
            double encMs,
            double attnMs,
            double decMs,
            double memMs,
            double totalMs,
            float objLogit,
            float iou,
            int ramUpdates,
            int drmUpdates
    ) {}

    static { System.loadLibrary("mya1yolo"); }

    private static native boolean resizeNchwU8(Bitmap image, ByteBuffer dstNchw, int iw, int ih);
    private static native boolean resizeNchwFloat(Bitmap image, FloatBuffer dstNchw, int iw, int ih);
    private static native int pickSamuraiMask(FloatBuffer masks, FloatBuffer scores, int numMasks,
                                              int mw, int mh, float predX, float predY, float predW, float predH);
    private static native void postMaskFloat(FloatBuffer masks, int maskIdx, int mw, int mh,
                                             FloatBuffer maskForMem, int iw, int ih,
                                             boolean binarize, boolean absent,
                                             Bitmap overlayBmp, float[] statsOut);

    private static FloatBuffer allocFloat(int count) {
        return ByteBuffer.allocateDirect(count * 4).order(ByteOrder.nativeOrder()).asFloatBuffer();
    }

    private final EdgeTamMemory memory = new EdgeTamMemory();
    private final MaskAnchor anchor;
    private final MaskAnchor recent = new MaskAnchor();
    private final float[] local = new float[7];
    private final SportAim provisional = new SportAim();
    private boolean recentValid;
    private int holdOff;
    private final float[] noObjPtr = new float[EdgeTamMemory.PTR_DIM];
    private final float[] tmpMemFeat = new float[EdgeTamMemory.SLOT_FLOATS];
    private final float[] tmpObjPtr = new float[EdgeTamMemory.PTR_DIM];
    private final float[] stats = new float[7];

    private final int iw, ih, fw, fh, hr1W, hr1H, hr2W, hr2H, mw, mh, numMasks;
    private final Bitmap[] overlays;
    private int overlayIdx;

    private final OrtSession.SessionOptions htpOpts, cpuOpts;
    private final OrtSession encSession, promptSession, attnSession, decSession, memEncSession;
    private final boolean encImageUint8;

    // Reusable direct buffers & ORT tensors (zero per-frame heap allocations)
    private final ByteBuffer imgBufU8;
    private final FloatBuffer imgBufF32;
    private final FloatBuffer coordsBuf = allocFloat(4);
    private final FloatBuffer labelsBuf = allocFloat(2);
    private final FloatBuffer embBuf, hr1Buf, hr2Buf;
    private final FloatBuffer clickSparseBuf = allocFloat(3 * 256);
    private final FloatBuffer nullSparseBuf = allocFloat(3 * 256);
    private final FloatBuffer initPixBuf;

    private final FloatBuffer memBankBuf;
    private final FloatBuffer ptrBankBuf;
    private final FloatBuffer slotMaskBuf;
    private final FloatBuffer ptrMaskBuf;
    private final FloatBuffer attnPixBuf;

    private final FloatBuffer masksBuf, scoresBuf, objPtrBuf;
    private final FloatBuffer objLogitBuf = allocFloat(1);

    private final FloatBuffer maskForMemBuf;
    private final FloatBuffer memFeatOutBuf = allocFloat(EdgeTamMemory.SLOT_FLOATS);

    private final OnnxTensor imgT, coordsT, labelsT;
    private final OnnxTensor embT, hr1T, hr2T, clickSparseT, nullSparseT, initPixT;
    private final OnnxTensor memBankT, ptrBankT, slotMaskT, ptrMaskT, attnPixT;
    private final OnnxTensor masksT, scoresT, objPtrT, objLogitT;
    private final OnnxTensor maskForMemT, memFeatOutT;

    private final Map<String, OnnxTensor> encIn, encOut;
    private final Map<String, OnnxTensor> promptIn, promptClickOut, promptNullOut;
    private final Map<String, OnnxTensor> attnIn, attnOut;
    private final Map<String, OnnxTensor> decInInit, decInTrack, decOut;
    private final Map<String, OnnxTensor> memEncIn, memEncOut;

    EdgeTam(Context context) throws Exception {
        this(context, "edgetam");
    }

    EdgeTam(Context context, String prefix) throws Exception {
        long t0 = System.nanoTime();
        Context app = context.getApplicationContext();
        String dir = app.getApplicationInfo().nativeLibraryDir;
        Os.setenv("ADSP_LIBRARY_PATH", dir + ";/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp", true);

        try (InputStream in = app.getAssets().open("edgetam_no_obj_ptr.bin")) {
            byte[] raw = in.readNBytes(EdgeTamMemory.PTR_DIM * 4);
            if (raw.length != EdgeTamMemory.PTR_DIM * 4) {
                throw new IllegalStateException("edgetam_no_obj_ptr.bin truncated");
            }
            ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(noObjPtr);
        }

        OrtEnvironment env = OrtEnvironment.getEnvironment();
        htpOpts = new OrtSession.SessionOptions();
        htpOpts.addConfigEntry("session.disable_cpu_ep_fallback", "1");
        HashMap<String, String> qnn = new HashMap<>();
        qnn.put("backend_path", dir + "/libQnnHtp.so");
        qnn.put("htp_performance_mode", "burst");
        htpOpts.addQnn(qnn);

        cpuOpts = new OrtSession.SessionOptions();
        cpuOpts.setIntraOpNumThreads(1);

        OrtSession sEnc = null, sPrm = null, sAttn = null, sDec = null, sMem = null;
        try {
            sEnc = loadAssetSession(app, env, htpOpts, prefix + "_encoder.onnx");
            sPrm = loadAssetSession(app, env, cpuOpts, "edgetam_prompt.onnx");
            sAttn = loadAssetSession(app, env, htpOpts, prefix + "_mem_attn.onnx");
            sDec = loadAssetSession(app, env, htpOpts, prefix + "_decoder.onnx");
            sMem = loadAssetSession(app, env, htpOpts, prefix + "_mem_enc.onnx");
            encSession = sEnc;
            promptSession = sPrm;
            attnSession = sAttn;
            decSession = sDec;
            memEncSession = sMem;

            TensorInfo imgInfo = (TensorInfo) encSession.getInputInfo().get("image").getInfo();
            long[] imgShape = imgInfo.getShape();
            ih = (int) imgShape[2];
            iw = (int) imgShape[3];
            fh = ih / 16;
            fw = iw / 16;
            hr1H = ih / 4;
            hr1W = iw / 4;
            hr2H = ih / 8;
            hr2W = iw / 8;

            TensorInfo maskInfo = (TensorInfo) decSession.getOutputInfo().get("masks").getInfo();
            long[] maskShape = maskInfo.getShape();
            numMasks = (int) maskShape[1];
            mh = (int) maskShape[2];
            mw = (int) maskShape[3];
            memory.setMaskArea(mw * mh);

            TensorInfo ptrInfo = (TensorInfo) decSession.getOutputInfo().get("obj_ptr").getInfo();
            long[] ptrShape = ptrInfo.getShape();

            overlays = new Bitmap[]{
                    Bitmap.createBitmap(mw, mh, Bitmap.Config.ARGB_8888),
                    Bitmap.createBitmap(mw, mh, Bitmap.Config.ARGB_8888)
            };

            encImageUint8 = imgInfo.type == OnnxJavaType.UINT8;
            anchor = !encImageUint8 && iw == 768 && ih == 512 && mw == 192 && mh == 128
                    ? new MaskAnchor() : null;
            if (encImageUint8) {
                imgBufU8 = ByteBuffer.allocateDirect(3 * ih * iw).order(ByteOrder.nativeOrder());
                imgBufF32 = null;
                imgT = OnnxTensor.createTensor(env, imgBufU8, new long[]{1, 3, ih, iw}, OnnxJavaType.UINT8);
            } else {
                imgBufU8 = null;
                imgBufF32 = allocFloat(3 * ih * iw);
                imgT = OnnxTensor.createTensor(env, imgBufF32, new long[]{1, 3, ih, iw});
            }

            embBuf = allocFloat(256 * fh * fw);
            hr1Buf = allocFloat(32 * hr1H * hr1W);
            hr2Buf = allocFloat(64 * hr2H * hr2W);
            initPixBuf = allocFloat(256 * fh * fw);
            attnPixBuf = allocFloat(256 * fh * fw);
            masksBuf = allocFloat(numMasks * mh * mw);
            scoresBuf = allocFloat(numMasks);
            int ptrTotal = 1;
            for (long d : ptrShape) ptrTotal *= (int) d;
            objPtrBuf = allocFloat(ptrTotal);
            maskForMemBuf = allocFloat(ih * iw);

            coordsT = OnnxTensor.createTensor(env, coordsBuf, new long[]{1, 2, 2});
            labelsT = OnnxTensor.createTensor(env, labelsBuf, new long[]{1, 2});
            embT = OnnxTensor.createTensor(env, embBuf, new long[]{1, 256, fh, fw});
            hr1T = OnnxTensor.createTensor(env, hr1Buf, new long[]{1, 32, hr1H, hr1W});
            hr2T = OnnxTensor.createTensor(env, hr2Buf, new long[]{1, 64, hr2H, hr2W});
            clickSparseT = OnnxTensor.createTensor(env, clickSparseBuf, new long[]{1, 3, 256});
            nullSparseT = OnnxTensor.createTensor(env, nullSparseBuf, new long[]{1, 3, 256});
            initPixT = OnnxTensor.createTensor(env, initPixBuf, new long[]{1, 256, fh, fw});

            int slots = Math.toIntExact(((TensorInfo) sAttn.getInputInfo().get("mem_feats").getInfo()).getShape()[1]);
            if (slots != 3 && slots != EdgeTamMemory.NUM_SLOTS)
                throw new IllegalStateException("Unexpected EdgeTAM memory slots: " + slots);
            memBankBuf = allocFloat(slots * EdgeTamMemory.SLOT_FLOATS);
            ptrBankBuf = allocFloat(slots * EdgeTamMemory.PTR_DIM);
            slotMaskBuf = allocFloat(slots);
            ptrMaskBuf = allocFloat(slots);
            memBankT = OnnxTensor.createTensor(env, memBankBuf, new long[]{1, slots, EdgeTamMemory.TOKENS_PER_SLOT, EdgeTamMemory.MEM_DIM});
            ptrBankT = OnnxTensor.createTensor(env, ptrBankBuf, new long[]{1, slots, EdgeTamMemory.PTR_DIM});
            slotMaskT = OnnxTensor.createTensor(env, slotMaskBuf, new long[]{1, slots});
            ptrMaskT = OnnxTensor.createTensor(env, ptrMaskBuf, new long[]{1, slots});
            attnPixT = OnnxTensor.createTensor(env, attnPixBuf, new long[]{1, 256, fh, fw});

            masksT = OnnxTensor.createTensor(env, masksBuf, new long[]{1, numMasks, mh, mw});
            scoresT = OnnxTensor.createTensor(env, scoresBuf, new long[]{1, numMasks});
            objPtrT = OnnxTensor.createTensor(env, objPtrBuf, ptrShape);
            objLogitT = OnnxTensor.createTensor(env, objLogitBuf, new long[]{1, 1});

            maskForMemT = OnnxTensor.createTensor(env, maskForMemBuf, new long[]{1, 1, ih, iw});
            memFeatOutT = OnnxTensor.createTensor(env, memFeatOutBuf, new long[]{1, EdgeTamMemory.TOKENS_PER_SLOT, EdgeTamMemory.MEM_DIM});

            encIn = Collections.singletonMap("image", imgT);
            encOut = mapOf(
                    "image_embeddings", embT,
                    "high_res_features1", hr1T,
                    "high_res_features2", hr2T,
                    "pix_feat", initPixT);

            promptIn = mapOf("unnorm_coords", coordsT, "labels", labelsT);
            promptClickOut = Collections.singletonMap("sparse_embedding", clickSparseT);
            promptNullOut = Collections.singletonMap("sparse_embedding", nullSparseT);

            // Precompute constant null sparse_embedding (labels=-1) once for 0 ms tracking frames!
            coordsBuf.clear();
            coordsBuf.put(0f).put(0f).put(0f).put(0f);
            coordsBuf.rewind();
            labelsBuf.clear();
            labelsBuf.put(-1f).put(-1f);
            labelsBuf.rewind();
            try (OrtSession.Result ignored = promptSession.run(promptIn, Collections.emptySet(), promptNullOut)) {}

            attnIn = mapOf(
                    "curr_feat", embT,
                    "mem_feats", memBankT,
                    "obj_ptrs", ptrBankT,
                    "slot_mask", slotMaskT,
                    "ptr_mask", ptrMaskT);
            attnOut = Collections.singletonMap("pix_feat", attnPixT);

            decInInit = mapOf(
                    "image_embeddings", initPixT,
                    "high_res_features1", hr1T,
                    "high_res_features2", hr2T,
                    "sparse_embedding", clickSparseT);
            decInTrack = mapOf(
                    "image_embeddings", attnPixT,
                    "high_res_features1", hr1T,
                    "high_res_features2", hr2T,
                    "sparse_embedding", nullSparseT);
            decOut = mapOf(
                    "masks", masksT,
                    "scores", scoresT,
                    "obj_ptr", objPtrT,
                    "object_score_logits", objLogitT);

            memEncIn = mapOf("pix_feat", embT, "mask_for_mem", maskForMemT);
            memEncOut = Collections.singletonMap("maskmem_features", memFeatOutT);

            Log.i("MyA1-NPU", String.format(Locale.US,
                    "EdgeTAM [%s] %dx%d (mask %dx%d x%d, slots=%d) HTP v79 ready in %.1f ms",
                    prefix, iw, ih, mw, mh, numMasks, slots, (System.nanoTime() - t0) / 1e6));
        } catch (Exception | LinkageError e) {
            closeQuiet(sEnc);
            closeQuiet(sPrm);
            closeQuiet(sAttn);
            closeQuiet(sDec);
            closeQuiet(sMem);
            htpOpts.close();
            cpuOpts.close();
            throw e;
        }
    }

    private static OrtSession loadAssetSession(Context app, OrtEnvironment env,
                                               OrtSession.SessionOptions opts, String file) throws Exception {
        try (var asset = app.getAssets().openFd(file);
             var stream = new FileInputStream(asset.getFileDescriptor())) {
            var mapped = stream.getChannel().map(FileChannel.MapMode.READ_ONLY,
                    asset.getStartOffset(), asset.getLength());
            return env.createSession(mapped, opts);
        }
    }

    private static Map<String, OnnxTensor> mapOf(Object... kv) {
        HashMap<String, OnnxTensor> m = new HashMap<>(kv.length);
        for (int i = 0; i < kv.length; i += 2) {
            m.put((String) kv[i], (OnnxTensor) kv[i + 1]);
        }
        return Collections.unmodifiableMap(m);
    }

    private void prepareImage(Bitmap frame) {
        boolean ok = encImageUint8
                ? resizeNchwU8(frame, imgBufU8, iw, ih)
                : resizeNchwFloat(frame, imgBufF32, iw, ih);
        if (!ok) throw new IllegalStateException("EdgeTAM 无法读取帧位图");
    }

    private void copyObjPtr(int maskIdx) {
        int off = (numMasks > 1 ? maskIdx : 0) * EdgeTamMemory.PTR_DIM;
        objPtrBuf.position(off);
        objPtrBuf.get(tmpObjPtr, 0, EdgeTamMemory.PTR_DIM);
        objPtrBuf.rewind();
    }

    boolean active() { return memory.active(); }
    FollowPoint.State state() { return memory.state(); }
    FollowPoint.Speed speed() { return memory.speed(); }
    void setSpeed(FollowPoint.Speed s) { memory.setSpeed(s); }
    Tracks.Box predictedBox(long timeNs) { return memory.predictedBox(timeNs); }
    void reset() {
        memory.clear();
        recentValid = false;
        holdOff = 0;
        if (anchor != null) anchor.clear();
    }

    /** Frame 0: segments object at normalized click (normX, normY) and anchors permanent Slot 0 memory. */
    StepResult initClick(Bitmap frame, float normX, float normY, long timeNs) throws Exception {
        return initClick(frame, normX, normY, timeNs, null);
    }

    StepResult initClick(Bitmap frame, float normX, float normY, long timeNs, AfSink afSink) throws Exception {
        recentValid = false;
        holdOff = 0;
        long tStart = System.nanoTime();
        prepareImage(frame);

        float cx = Math.max(0f, Math.min(1f, normX));
        float cy = Math.max(0f, Math.min(1f, normY));
        coordsBuf.clear();
        coordsBuf.put(cx).put(cy).put(0f).put(0f);
        coordsBuf.rewind();
        labelsBuf.clear();
        labelsBuf.put(1f).put(-1f);
        labelsBuf.rewind();
        try (OrtSession.Result ignored = promptSession.run(promptIn, Collections.emptySet(), promptClickOut)) {}

        long t0 = System.nanoTime();
        try (OrtSession.Result ignored = encSession.run(encIn, Collections.emptySet(), encOut)) {}
        double encMs = (System.nanoTime() - t0) / 1e6;

        long t1 = System.nanoTime();
        try (OrtSession.Result ignored = decSession.run(decInInit, Collections.emptySet(), decOut)) {}
        double decMs = (System.nanoTime() - t1) / 1e6;

        int best = numMasks > 1
                ? pickSamuraiMask(masksBuf, scoresBuf, numMasks, mw, mh, 0f, 0f, 0f, 0f)
                : 0;
        float score = scoresBuf.get(best);
        float objLogit = objLogitBuf.get(0);
        // Compute aim point first and emit AF BEFORE painting overlay or running mem_enc!
        postMaskFloat(masksBuf, best, mw, mh, null, iw, ih, true, false, null, stats);
        if (anchor != null) anchor.seed(imgBufF32, masksBuf, best, stats);
        int fgPixels = (int) stats[0];
        float aimX = fgPixels > 0 ? stats[1] : cx;
        float aimY = fgPixels > 0 ? stats[2] : cy;
        float minX = stats[3], minY = stats[4], maxX = stats[5], maxY = stats[6];
        float bw = fgPixels > 0 ? Math.max(0.04f, maxX - minX) : 0.14f;
        float bh = fgPixels > 0 ? Math.max(0.04f, maxY - minY) : 0.14f;
        float bx = fgPixels > 0 ? (minX + maxX) * 0.5f : cx;
        float by = fgPixels > 0 ? (minY + maxY) * 0.5f : cy;

        if (afSink != null) {
            afSink.onDecision(new EdgeTamMemory.Decision(
                    FollowPoint.State.LOCKED, true, false, true,
                    aimX, aimY, aimX, aimY, EdgeTamMemory.StoreAction.NONE,
                    Math.max(0f, Math.min(1f, score))), objLogit, bw, bh);
        }

        Bitmap overlay = nextOverlay();
        postMaskFloat(masksBuf, best, mw, mh, maskForMemBuf, iw, ih, true, false, overlay, null);

        long t2 = System.nanoTime();
        try (OrtSession.Result ignored = memEncSession.run(memEncIn, Collections.emptySet(), memEncOut)) {}
        double memMs = (System.nanoTime() - t2) / 1e6;

        memFeatOutBuf.rewind();
        memFeatOutBuf.get(tmpMemFeat);
        copyObjPtr(best);
        if (objLogit <= 0f) {
            System.arraycopy(noObjPtr, 0, tmpObjPtr, 0, EdgeTamMemory.PTR_DIM);
        }
        memory.initConditioning(tmpMemFeat, tmpObjPtr, aimX, aimY, bw, bh, fgPixels, timeNs);

        double totalMs = (System.nanoTime() - tStart) / 1e6;
        Tracks.Box box = new Tracks.Box(0, Math.max(0f, Math.min(1f, score)), bx, by, bw, bh);
        return new StepResult(
                FollowPoint.State.LOCKED, true, false, true,
                aimX, aimY, aimX, aimY, box, overlay,
                frame.getWidth(), frame.getHeight(),
                encMs, 0.0, decMs, memMs, totalMs,
                objLogit, score, memory.ramUpdates(), memory.drmUpdates());
    }

    /** Tracking frames 1..N: FP16 encoder -> W8A16 mem_attn -> W8A16 decoder -> immediate AF -> overlay/mem_enc. */
    StepResult track(Bitmap frame, long timeNs) throws Exception {
        return track(frame, timeNs, null);
    }

    StepResult track(Bitmap frame, long timeNs, AfSink afSink) throws Exception {
        return track(frame, timeNs, afSink, -1L, false);
    }

    StepResult track(Bitmap frame, long timeNs, AfSink afSink, long returnNs) throws Exception {
        return track(frame, timeNs, afSink, returnNs, false);
    }

    StepResult track(Bitmap frame, long timeNs, AfSink afSink, long returnNs, boolean turbo) throws Exception {
        return track(frame,timeNs,afSink,returnNs,turbo,null);
    }

    StepResult track(Bitmap frame, long timeNs, AfSink afSink, long returnNs, boolean turbo,
                     SpotSink spot) throws Exception {
        long tStart = System.nanoTime();
        prepareImage(frame);
        boolean early = false;
        boolean eligible = spot != null && turbo && anchor != null;
        if (eligible && recentValid && holdOff == 0 && recent.locate(imgBufF32, local)) {
            long age = System.nanoTime() - timeNs;
            if (age >= 0 && age <= 12_000_000L && memory.previewSpot(local[1],local[2],timeNs,
                    AfLatency.horizon(age,returnNs,true),provisional)) {
                early = spot.send(provisional.x,provisional.y,local[5]-local[3],local[6]-local[4]);
            }
        }
        recentValid = false;
        if (holdOff > 0) holdOff--;

        long t0 = System.nanoTime();
        try (OrtSession.Result ignored = encSession.run(encIn, Collections.emptySet(), encOut)) {}
        double encMs = (System.nanoTime() - t0) / 1e6;

        memory.packIntoBuffers(memBankBuf, ptrBankBuf, slotMaskBuf, ptrMaskBuf);
        long t1 = System.nanoTime();
        try (OrtSession.Result ignored = attnSession.run(attnIn, Collections.emptySet(), attnOut)) {}
        double attnMs = (System.nanoTime() - t1) / 1e6;

        long t2 = System.nanoTime();
        try (OrtSession.Result ignored = decSession.run(decInTrack, Collections.emptySet(), decOut)) {}
        double decMs = (System.nanoTime() - t2) / 1e6;

        Tracks.Box pred = (numMasks > 1 && memory.state() == FollowPoint.State.LOCKED)
                ? memory.predictedBox(timeNs) : null;
        int best = numMasks > 1
                ? pickSamuraiMask(masksBuf, scoresBuf, numMasks, mw, mh,
                        pred != null ? pred.x() : 0f, pred != null ? pred.y() : 0f,
                        pred != null ? pred.w() : 0f, pred != null ? pred.h() : 0f)
                : 0;
        float score = scoresBuf.get(best);
        float objLogit = objLogitBuf.get(0);
        boolean absent = objLogit <= 0f;

        // 1. Stats-only pass (<0.08 ms) -> evaluate & emit AF immediately BEFORE painting overlay or mem_enc!
        postMaskFloat(masksBuf, best, mw, mh, null, iw, ih, false, absent, null, stats);
        if (anchor != null && memory.state() == FollowPoint.State.LOCKED)
            anchor.refine(imgBufF32, masksBuf, best, stats, timeNs);
        int fgPixels = (int) stats[0];
        float aimX = stats[1], aimY = stats[2];
        float minX = stats[3], minY = stats[4], maxX = stats[5], maxY = stats[6];
        float bw = maxX - minX, bh = maxY - minY;
        float bx = (minX + maxX) * 0.5f, by = (minY + maxY) * 0.5f;

        EdgeTamMemory.Decision decision = memory.evaluate(objLogit, score, fgPixels, aimX, aimY, bw, bh, timeNs,
                returnNs < 0 ? 65_000_000L : AfLatency.horizon(System.nanoTime()-timeNs, returnNs, turbo));
        if (anchor != null && decision.justReacquired())
            anchor.seed(imgBufF32, masksBuf, best, stats);
        if (early) {
            // Validate the raw location, not the predicted point (different delivery times).
            if (!decision.visible() || Math.hypot(local[1]-aimX,local[2]-aimY) > .016) {
                holdOff = 4;
            } else {
                memory.rememberSpot(provisional,timeNs);
                decision = new EdgeTamMemory.Decision(decision.state(),true,false,false,
                        provisional.x,provisional.y,decision.filteredX(),decision.filteredY(),
                        decision.storeAction(),decision.normIou());
            }
        }
        if (afSink != null) {
            afSink.onDecision(decision, objLogit, Math.max(0.04f, bw), Math.max(0.04f, bh));
        }
        if (eligible && decision.visible() && !decision.justReacquired() && objLogit >= 2f
                && decision.normIou() >= .5f && holdOff == 0) {
            recent.seed(imgBufF32, masksBuf, best, stats);
            System.arraycopy(stats,0,local,0,stats.length);
            recentValid = true;
        }

        // 2. Now paint UI overlay + optional memory encoding IN PARALLEL while USB already moves the AF point!
        Bitmap overlay = nextOverlay();
        boolean storeMem = decision.storeAction() != EdgeTamMemory.StoreAction.NONE;
        postMaskFloat(masksBuf, best, mw, mh, storeMem ? maskForMemBuf : null,
                iw, ih, false, absent, overlay, null);

        double memMs = 0.0;
        if (storeMem) {
            long t3 = System.nanoTime();
            try (OrtSession.Result ignored = memEncSession.run(memEncIn, Collections.emptySet(), memEncOut)) {}
            memMs = (System.nanoTime() - t3) / 1e6;

            memFeatOutBuf.rewind();
            memFeatOutBuf.get(tmpMemFeat);
            copyObjPtr(best);
            memory.commitMemory(decision.storeAction(), tmpMemFeat, tmpObjPtr);
        }

        double totalMs = (System.nanoTime() - tStart) / 1e6;
        Tracks.Box box = decision.visible()
                ? new Tracks.Box(0, decision.normIou(), bx, by, Math.max(0.03f, bw), Math.max(0.03f, bh))
                : null;
        return new StepResult(
                decision.state(), decision.visible(), decision.justReacquired(),
                decision.emitAf(), decision.afX(), decision.afY(),
                decision.filteredX(), decision.filteredY(),
                box, decision.visible() ? overlay : null,
                frame.getWidth(), frame.getHeight(),
                encMs, attnMs, decMs, memMs, totalMs,
                objLogit, decision.normIou(), memory.ramUpdates(), memory.drmUpdates());
    }

    private Bitmap nextOverlay() {
        overlayIdx ^= 1;
        return overlays[overlayIdx];
    }

    private static void closeQuiet(AutoCloseable c) {
        if (c == null) return;
        try { c.close(); } catch (Exception ignored) {}
    }

    @Override
    public void close() throws OrtException {
        closeQuiet(imgT); closeQuiet(coordsT); closeQuiet(labelsT);
        closeQuiet(embT); closeQuiet(hr1T); closeQuiet(hr2T);
        closeQuiet(clickSparseT); closeQuiet(nullSparseT); closeQuiet(initPixT);
        closeQuiet(memBankT); closeQuiet(ptrBankT); closeQuiet(slotMaskT); closeQuiet(ptrMaskT); closeQuiet(attnPixT);
        closeQuiet(masksT); closeQuiet(scoresT); closeQuiet(objPtrT); closeQuiet(objLogitT);
        closeQuiet(maskForMemT); closeQuiet(memFeatOutT);
        closeQuiet(encSession); closeQuiet(promptSession); closeQuiet(attnSession);
        closeQuiet(decSession); closeQuiet(memEncSession);
        htpOpts.close();
        cpuOpts.close();
        if (overlays != null) {
            for (Bitmap b : overlays) if (b != null && !b.isRecycled()) b.recycle();
        }
    }
}
