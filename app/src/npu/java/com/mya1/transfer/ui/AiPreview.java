package com.mya1.transfer.ui;

import android.app.Dialog;
import android.graphics.*;
import android.media.MediaMetadataRetriever;
import android.net.Uri;
import android.os.SystemClock;
import android.util.Log;
import android.view.*;
import android.widget.*;
import androidx.activity.result.contract.ActivityResultContracts;

import com.google.android.material.chip.Chip;
import com.google.android.material.chip.ChipGroup;
import com.mya1.transfer.BuildConfig;
import com.mya1.transfer.databinding.ActivityRemoteLiveViewBinding;
import java.io.InputStream;
import java.util.*;
import java.util.concurrent.*;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;

final class AiPreview {
    private static final ExecutorService WORKER = Executors.newSingleThreadExecutor();
    private enum Mode {
        EDGETAM_768_FAST("EdgeTAM · 768×768 快速 · 3 槽记忆", "EdgeTAM 768 快速", "edgetam768fast", false),
        EDGETAM("EdgeTAM · 1024×1024 最高精度 (FP16+SAMURAI)", "EdgeTAM 1024", "edgetam", false),
        LARGE_960_INT8("YOLO26l · 960×640 混合 INT8 · 推荐", "26l 960 INT8", "head_l_960.onnx", false),
        YOLOE_LARGE_960_INT8("YOLOE-26l · 960×640 混合 INT8 · 自由词", "YOLOE-26l 960", "yoloe26l_960_int8.onnx", true),
        SMALL("YOLO26s · 640×448 混合 INT8 · 极低延迟", "26s INT8", "head_s.onnx", false);

        final String title, shortTitle, asset;
        final boolean openVocab;
        Mode(String title, String shortTitle, String asset, boolean openVocab) {
            this.title = title;
            this.shortTitle = shortTitle;
            this.asset = asset;
            this.openVocab = openVocab;
        }

        boolean isEdgeTam() { return this == EDGETAM_768_FAST || this == EDGETAM; }

        boolean singleLane() {
            return isEdgeTam() || asset.contains("_960");
        }

        static Mode[] available() {
            List<Mode> list = new ArrayList<>();
            for (Mode m : values()) {
                if (!m.openVocab || BuildConfig.ENABLE_YOLOE) list.add(m);
            }
            return list.toArray(new Mode[0]);
        }

        static Mode selected(android.content.Context c) {
            String key = c.getSharedPreferences("npu",0).getString("mode","");
            for (Mode mode : available()) if (mode.name().equals(key)) return mode;
            return LARGE_960_INT8;
        }
    }

    private final ActivityRemoteLiveViewBinding ui;
    private final TrackView overlay;
    private volatile Mode mode;
    private final TextView status;
    private final TextView modelBtn;
    private final TextView promptBtn;
    private final TextView speedBtn;
    private static final ExecutorService SECOND = Executors.newSingleThreadExecutor();
    private volatile Run active;
    private record Display(Yolo26.Result result, Map<Integer, float[]> descriptors,
                           EdgeTam.StepResult edgeTam,
                           FollowPoint.State yoloState, int yoloSelectedId,
                           float yoloFx, float yoloFy, Tracks.Box yoloSearchBox, boolean yoloHasApp,
                           long receivedNs, double elapsedMs) {}
    private volatile long lastStatus;
    // Do not hardcode device/SoC affinity locks so Snapdragon 8 Elite / 8 Elite Gen 5
    // and other arm64 devices are all scheduled cleanly via DecodeHint + OS scheduler.
    private static final boolean SHARE_CPU = false;
    private boolean decoderPinned; // Decoder thread only.

    interface Callbacks {
        default void onFollow(float x, float y) { onFollow(x, y, 0.12f, 0.14f, 0L); }
        default void onFollow(float x, float y, long receivedNs) { onFollow(x, y, 0.12f, 0.14f, receivedNs); }
        void onFollow(float x, float y, float boxW, float boxH, long receivedNs);
        default long returnNs() { return 4_000_000L; }
        default boolean isTurbo() { return false; }
        void onSearching();
        void onUnlocked();
        default void onFrameAnalyzed(long receivedNs) {}
    }

    private final Callbacks callbacks;
    private final Object targetLock = new Object();
    private final FollowPoint target = new FollowPoint();
    private Display visible;
    private volatile long lock;
    private final AtomicLong generation = new AtomicLong();
    private volatile long lastResultNs;
    private volatile boolean halfPressed;
    private volatile boolean refreshAfterShutter;

    long lockToken() {
        long token = lock;
        if (token == 0) return 0;
        return System.nanoTime() - lastResultNs < 450_000_000L ? token : 0;
    }

    /** Returns max ms USB readLoop should wait for AI AF on the just-received frame before reading next JPEG. */
    int afPriorityWaitMs() {
        Run r = active;
        if (r == null) return 0;
        if (r.runMode.isEdgeTam()) {
            if (!r.edgeTamTracking && lock == 0) return 0;
            return r.runMode == Mode.EDGETAM ? 30 : 24;
        }
        return lock != 0 ? 16 : 0;
    }

    /**
     * Predictive Turbo AF yield: if AI is actively tracking and its current in-flight inference
     * is estimated to finish within 7 ms, returns a bounded wait (2..8 ms) so USB dispatches
     * the AF command with ~0 ms queue delay instead of starting another H_MONI read right before AF!
     */
    int turboAfWaitMs(long[] frameNsOut) {
        Run r = active;
        if (r == null) return 0;
        boolean trackingNow = r.runMode.isEdgeTam() ? (r.edgeTamTracking || lock != 0) : (lock != 0);
        if (!trackingNow) return 0;
        long startNs = r.inferStartNs;
        long frameNs = r.inferFrameNs;
        if (startNs == 0L || frameNs == 0L) return 0;
        long elapsedNs = System.nanoTime() - startNs;
        long remNs = r.emaInferNs - elapsedNs;
        if (remNs > 7_000_000L) return 0;
        if (frameNsOut != null && frameNsOut.length > 0) frameNsOut[0] = frameNs;
        long waitMs = (remNs + 2_500_000L) / 1_000_000L;
        return (int) Math.max(2L, Math.min(8L, waitMs));
    }

    void afState(long token, boolean pressed) {
        if (lock != token) return;
        halfPressed = pressed;
        lastStatus = 0;
    }

    void requestFollowRefresh() {
        Run r = active;
        boolean tActive;
        synchronized (targetLock) { tActive = target.active(); }
        if (tActive || (r != null && r.runMode.isEdgeTam() && lock != 0)) {
            refreshAfterShutter = true;
            halfPressed = false;
            lastStatus = 0;
        }
    }

    void unlock() {
        Run r = active;
        boolean tActive;
        synchronized (targetLock) {
            tActive = target.active();
            target.clear();
        }
        boolean wasActive = (lock != 0 || tActive || (r != null && r.edgeTamTracking));
        lock = 0;
        halfPressed = false;
        refreshAfterShutter = false;
        if (r != null && r.runMode.isEdgeTam()) {
            r.requestEdgeTamReset();
        }
        overlay.mask(null);
        overlay.select(0);
        overlay.searching(null);
        lastStatus = 0;
        if (wasActive) callbacks.onUnlocked();
    }

    boolean select(float x, float y, LiveImage displayed) {
        Run r = active;
        if (r == null) return false;
        if (r.runMode.isEdgeTam()) {
            if (displayed==null) return false;
            r.requestEdgeTamClick(x, y, displayed);
            lastResultNs = System.nanoTime();
            lock = generation.incrementAndGet();
            halfPressed = false;
            refreshAfterShutter = false;
            overlay.searching(null);
            overlay.select(1);
            overlay.filterPoint(x, y);
            lastStatus = 0;
            callbacks.onFollow(x, y);
            return true;
        }
        if (visible == null || System.nanoTime() - visible.receivedNs() > 200_000_000L) return false;
        Tracks.Box box;
        int selId;
        float fx, fy;
        synchronized (targetLock) {
            box = target.select(visible.result().marks(), visible.descriptors(), x, y, visible.receivedNs());
            if (box == null) return false;
            selId = target.id();
            fx = target.filteredX();
            fy = target.filteredY();
        }
        lastResultNs = visible.receivedNs();
        lock = generation.incrementAndGet();
        halfPressed = false;
        refreshAfterShutter = false;
        overlay.searching(null);
        overlay.select(selId);
        overlay.filterPoint(fx, fy);
        lastStatus = 0;
        callbacks.onFollow(box.x(), box.y(), box.w(), box.h(), 0L);
        return true;
    }

    AiPreview(ActivityRemoteLiveViewBinding binding, Callbacks callbacks) {
        this.callbacks = callbacks;
        ui = binding;
        var ctx = ui.getRoot().getContext();
        mode = Mode.selected(ctx);
        target.setSpeed(FollowPoint.Speed.fromName(ctx.getSharedPreferences("npu", 0).getString("af_speed", null)));
        overlay = new TrackView(ctx);
        ui.viewfinderContainer.addView(overlay, 1);

        LinearLayout panel = new LinearLayout(ctx);
        panel.setOrientation(LinearLayout.VERTICAL);
        panel.setGravity(Gravity.END);

        status = new TextView(ctx);
        status.setBackgroundColor(0xbb000000);
        status.setTextColor(Color.WHITE);
        status.setPadding(18, 12, 18, 12);
        panel.addView(status, new LinearLayout.LayoutParams(-2, -2));

        modelBtn = new TextView(ctx);
        modelBtn.setBackgroundColor(0xcc222222);
        modelBtn.setTextColor(0xFFFFE082);
        modelBtn.setTextSize(12f);
        modelBtn.setPadding(18, 10, 18, 10);
        var modelLp = new LinearLayout.LayoutParams(-2, -2);
        modelLp.topMargin = 8;
        panel.addView(modelBtn, modelLp);

        promptBtn = new TextView(ctx);
        promptBtn.setBackgroundColor(0xcc262036);
        promptBtn.setTextColor(0xFFCE93D8);
        promptBtn.setTextSize(12f);
        promptBtn.setPadding(18, 10, 18, 10);
        var promptLp = new LinearLayout.LayoutParams(-2, -2);
        promptLp.topMargin = 8;
        panel.addView(promptBtn, promptLp);

        speedBtn = new TextView(ctx);
        speedBtn.setBackgroundColor(0xcc1a2332);
        speedBtn.setTextColor(0xFF80DEEA);
        speedBtn.setTextSize(12f);
        speedBtn.setPadding(18, 10, 18, 10);
        var speedLp = new LinearLayout.LayoutParams(-2, -2);
        speedLp.topMargin = 8;
        panel.addView(speedBtn, speedLp);
        refreshControls();

        ui.viewfinderContainer.addView(panel, new FrameLayout.LayoutParams(-2, -2, Gravity.END | Gravity.CENTER_VERTICAL));
        stop();

        modelBtn.setOnClickListener(v -> showModelPicker(ctx));
        promptBtn.setOnClickListener(v -> showPromptDialog(ctx, this::refreshControls));
        speedBtn.setOnClickListener(v -> applySpeed(target.speed().next()));
        speedBtn.setOnLongClickListener(v -> {
            FollowPoint.Speed[] all = FollowPoint.Speed.values();
            String[] items = {
                "柔和 · 电影慢移（强卡尔曼平滑 · 120ms）",
                "均衡 · 人像顺滑（中度平滑 · 50ms）",
                "灵敏 · 高频抓拍（60Hz 轻度前瞻 · 16ms）",
                "极速 · 运动打鸟（0ms 全帧率+SportAim 预测）"
            };
            new android.app.AlertDialog.Builder(ctx)
                    .setTitle("AI 跟焦速度 · 卡尔曼滤波")
                    .setSingleChoiceItems(items, target.speed().ordinal(), (dialog, i) -> {
                        applySpeed(all[i]);
                        dialog.dismiss();
                    }).show();
            return true;
        });
        status.setOnClickListener(v -> {
            if (active != null) stop();
            else startActiveRun("HTP 加载中…");
        });
        status.setOnLongClickListener(v -> {
            if (mode.openVocab) {
                showPromptDialog(ctx, this::refreshControls);
                return true;
            }
            showModelPicker(ctx);
            return true;
        });
        ui.imgLiveView.getViewTreeObserver().addOnPreDrawListener(() -> {
            overlay.setScaleX(ui.imgLiveView.getScaleX());
            overlay.setScaleY(ui.imgLiveView.getScaleY());
            return true;
        });
    }

    private void startActiveRun(String loadingText) {
        Run next = new Run(mode);
        active = next;
        next.primary.open();
        speedBtn.setVisibility(View.VISIBLE);
        status.setText(loadingText);
    }

    private void showModelPicker(android.content.Context ctx) {
        Mode[] modes = Mode.available();
        String[] titles = new String[modes.length];
        int checked = 0;
        for (int i = 0; i < modes.length; i++) {
            titles[i] = modes[i].title;
            if (modes[i] == mode) checked = i;
        }
        new android.app.AlertDialog.Builder(ctx)
                .setTitle("切换 AI 追踪模型")
                .setSingleChoiceItems(titles, checked, (dialog, i) -> {
                    Mode picked = modes[i];
                    dialog.dismiss();
                    if (picked == mode) return;
                    mode = picked;
                    ctx.getSharedPreferences("npu", 0).edit().putString("mode", picked.name()).apply();
                    refreshControls();
                    if (active != null) {
                        stop();
                        startActiveRun("切换 " + picked.shortTitle + " · HTP 加载中…");
                    }
                }).show();
    }

    private void applySpeed(FollowPoint.Speed next) {
        synchronized (targetLock) { target.setSpeed(next); }
        overlay.getContext().getSharedPreferences("npu", 0)
                .edit().putString("af_speed", next.name()).apply();
        refreshControls();
    }

    private void refreshControls() {
        modelBtn.setText("模型 · " + mode.shortTitle + " ▾");
        if (mode.openVocab) {
            List<String> ps = YoloeTextEncoder.loadSavedPrompts(overlay.getContext());
            promptBtn.setText("词表 (" + ps.size() + ") ▾");
            promptBtn.setVisibility(View.VISIBLE);
        } else {
            promptBtn.setVisibility(View.GONE);
        }
        speedBtn.setText("跟焦速度 · " + target.speed().label + " ▾");
    }

    boolean halfPreview() {
        return false;
    }

    void offer(LiveImage image, long receivedNs) {
        Run run=active;
        boolean share=run!=null && run.primary.pinned;
        if (share || decoderPinned) decoderPinned=Yolo26.liveAffinity(share);
        if (run!=null && run.order.offer(image,receivedNs)) run.schedule();
        else image.release();
    }

    private final class Run {
        final Mode runMode;
        final LiveOrder<LiveImage,Display> order=new LiveOrder<>(System.nanoTime(),LiveImage::release);
        final Tracks tracker;
        final Lane primary=new Lane(WORKER);
        final Lane backup=new Lane(SECOND);
        final android.content.Context context=overlay.getContext().getApplicationContext();
        String[] lastLabels;
        boolean backupStarted;
        int completed;
        volatile boolean edgeTamTracking;
        volatile long inferStartNs;
        volatile long inferFrameNs;
        volatile long emaInferNs = 12_000_000L;
        long lastAppRefreshNs;
        private volatile long selection;
        private long initialized; // primary worker only
        private FollowPoint.State lastEdgeState = FollowPoint.State.IDLE;

        void recordInferDuration(long durNs) {
            if (durNs <= 500_000L || durNs > 80_000_000L) return;
            emaInferNs += (durNs - emaInferNs) / 4L;
        }

        void requestEdgeTamClick(float x, float y, LiveImage displayed) {
            long ticket = ++selection;
            edgeTamTracking = true;
            displayed.retainForClick();
            // Anchor the actual tapped scene. The same single-thread executor serializes
            // init, track, reset and model release. New frames can replace pending work.
            primary.executor.execute(() -> {
                try {
                    if (active != this || ticket != selection || primary.edgeTam == null) return;
                    primary.edgeTam.reset();
                    primary.edgeTam.initClick(displayed.image,x,y,displayed.receivedNs);
                    if (ticket != selection || active != this) return;
                    initialized = ticket;
                    lastEdgeState = FollowPoint.State.LOCKED;
                } catch (Exception | LinkageError e) {
                    if (ticket == selection) primary.fail(e,null);
                } finally {
                    displayed.release();
                }
            });
        }

        void requestEdgeTamReset() {
            ++selection;
            edgeTamTracking = false;
            primary.executor.execute(() -> {
                if (primary.edgeTam != null) primary.edgeTam.reset();
                lastEdgeState = FollowPoint.State.IDLE;
                initialized = 0;
            });
        }

        Run(Mode runMode) {
            this.runMode = runMode;
            this.tracker = new Tracks(runMode.openVocab ? .28f : .4f);
        }

        void schedule() {
            if (active!=this || !order.pending()) return;
            if (!primary.submit()) backup.submit();
        }

        void render() {
            if (active != this) return;
            Display current = order.poll();
            if (current == null) return;
            visible = current;
            overlay.show(current.result());

            if (runMode.isEdgeTam()) {
                renderEdgeTam(current);
                return;
            }
            overlay.mask(null);

            FollowPoint.State yState = current.yoloState();
            if (yState == FollowPoint.State.SEARCHING) {
                overlay.select(0);
                overlay.searching(current.yoloSearchBox());
            } else if (yState == FollowPoint.State.LOCKED) {
                overlay.searching(null);
                overlay.select(current.yoloSelectedId());
                overlay.filterPoint(current.yoloFx(), current.yoloFy());
            } else {
                overlay.searching(null);
                overlay.select(0);
            }

            if (current.receivedNs() - lastStatus >= 250_000_000L || lastStatus == 0) {
                String header;
                if (yState == FollowPoint.State.SEARCHING) {
                    header = current.yoloHasApp()
                            ? "目标丢失 · 外观 Re-ID 搜寻中（点回中取消）"
                            : "目标丢失 · 搜寻附近同类（点回中取消）";
                } else if (yState == FollowPoint.State.LOCKED && lock != 0) {
                    header = "跟随 #" + current.yoloSelectedId()
                            + (halfPressed ? " · AF 半按中" : " · 正在选点")
                            + (current.yoloHasApp() ? " · Re-ID" : "");
                } else {
                    header = "点框持续 AF · 建议 AF-C";
                }
                status.setText(header + "\n" + summary(current.result()) + String.format(Locale.US,
                        "\n收帧至识别 %.1f ms", current.elapsedMs()));
                lastStatus = current.receivedNs();
            }
        }

        private void renderEdgeTam(Display current) {
            EdgeTam.StepResult step = current.edgeTam();
            if (step == null) {
                overlay.mask(null);
                overlay.select(0);
                overlay.searching(null);
                if (current.receivedNs() - lastStatus >= 250_000_000L || lastStatus == 0) {
                    status.setText(runMode.shortTitle + " 就绪 · 点画面任意物体锁焦\nAF 优先直发 · SAMURAI+DAM · 建议 AF-C");
                    lastStatus = current.receivedNs();
                }
                return;
            }
            overlay.mask(step.maskOverlay());
            FollowPoint.State nextState = step.state();
            if (nextState == FollowPoint.State.SEARCHING) {
                overlay.select(0);
                overlay.searching(new Tracks.Box(0, 0f, step.filteredX(), step.filteredY(), 0.16f, 0.16f));
            } else if (nextState == FollowPoint.State.LOCKED) {
                overlay.searching(null);
                overlay.select(1);
                overlay.filterPoint(step.filteredX(), step.filteredY());
            }

            if (current.receivedNs() - lastStatus >= 250_000_000L || lastStatus == 0) {
                String header;
                if (nextState == FollowPoint.State.SEARCHING) {
                    header = "EdgeTAM 遮挡搜寻中（记忆冻结防污染）";
                } else {
                    header = runMode.shortTitle + " 像素锁焦" + (halfPressed ? " · AF 半按中" : " · 正在选点");
                }
                double htpMs = step.encMs() + step.attnMs() + step.decMs() + step.memMs();
                status.setText(header + String.format(Locale.US,
                        "\nHTP %.1f ms (E%.1f+A%.1f+D%.1f+M%.1f)\nRAM %d · DRM %d · 整帧 %.1f ms",
                        htpMs, step.encMs(), step.attnMs(), step.decMs(), step.memMs(),
                        step.ramUpdates(), step.drmUpdates(), current.elapsedMs()));
                lastStatus = current.receivedNs();
            }
        }

        final class Lane {
            final ExecutorService executor;
            final AtomicBoolean idle=new AtomicBoolean();
            volatile boolean pinned;
            Yolo26 model; // Constructed, used and released on this lane only.
            EdgeTam edgeTam; // Constructed, used and released on primary lane only.
            int[] rowBuf = new int[1024];

            Lane(ExecutorService executor) { this.executor=executor; }

            private Map<Integer, float[]> extractDescriptors(Bitmap bmp, List<Tracks.Mark> marks, int filterLabel, int onlyId) {
                if (bmp == null || marks.isEmpty()) return Collections.emptyMap();
                if (rowBuf.length < bmp.getWidth()) rowBuf = new int[bmp.getWidth()];
                Map<Integer, float[]> map = new HashMap<>(marks.size() * 2);
                for (Tracks.Mark m : marks) {
                    if (onlyId != 0 && m.id() != onlyId) continue;
                    if (filterLabel >= 0 && m.box().label() != filterLabel) continue;
                    float[] d = AppearanceDescriptor.extract(bmp, m.box(), rowBuf);
                    if (d != null) map.put(m.id(), d);
                }
                return map;
            }

            void open() {
                executor.execute(() -> {
                    if (active!=Run.this) return;
                    try {
                        try { android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_URGENT_DISPLAY); }
                        catch (SecurityException ignored) { }
                        if (runMode.isEdgeTam()) {
                            edgeTam = new EdgeTam(context, runMode.asset);
                            edgeTam.setSpeed(target.speed());
                        } else {
                            model = new Yolo26(context, runMode.asset);
                        }
                        if (this==primary && SHARE_CPU) pinned=Yolo26.liveAffinity(true);
                        idle.set(true);
                        schedule();
                    } catch (Exception | LinkageError error) { fail(error,null); }
                });
            }

            boolean submit() {
                if (!idle.compareAndSet(true,false)) return false;
                executor.execute(this::process);
                return true;
            }

            void process() {
                var frame=order.take();
                try {
                    if (frame!=null && active==Run.this) {
                        if (runMode.isEdgeTam()) {
                            processEdgeTam(frame);
                        } else {
                            long inferT0 = System.nanoTime();
                            inferStartNs = inferT0;
                            inferFrameNs = frame.receivedNs();
                            var detection=model.infer(frame.image().image,() -> order.discardIfLate(frame));
                            boolean post=detection!=null && order.finish(frame,() -> {
                                long time=frame.receivedNs();
                                if (!Arrays.equals(lastLabels, detection.labels())) {
                                    tracker.reset();
                                    lastLabels = detection.labels();
                                    overlay.post(AiPreview.this::unlock);
                                }
                                var result=detection.track(tracker,time/1_000_000L);
                                completed++;
                                // AF-FIRST: skip CPU Re-ID histogram work on steady-ID locked frames BEFORE emitting AF!
                                FollowPoint.State yState = FollowPoint.State.IDLE;
                                int yId = 0;
                                float yFx = 0.5f, yFy = 0.5f;
                                Tracks.Box ySearch = null;
                                boolean yHasApp = false;
                                boolean emittedAf = false;
                                boolean needPostAppRefresh = false;
                                boolean targetWasActive;
                                boolean exactIdMatch = false;
                                int targetLabel = -1;
                                synchronized (targetLock) {
                                    targetWasActive = target.active();
                                    if (targetWasActive) {
                                        exactIdMatch = target.hasExactId(result.marks());
                                        targetLabel = target.label();
                                    }
                                }
                                Map<Integer, float[]> descs = (!targetWasActive)
                                        ? extractDescriptors(frame.image().image, result.marks(), -1, 0)
                                        : (exactIdMatch
                                            ? Collections.emptyMap()
                                            : extractDescriptors(frame.image().image, result.marks(), targetLabel, 0));
                                long horizonNs = AfLatency.horizon(
                                        System.nanoTime() - time, callbacks.returnNs(), callbacks.isTurbo());
                                synchronized (targetLock) {
                                    if (target.active()) {
                                        FollowPoint.State prevState = target.state();
                                        lastResultNs = time;
                                        var box = target.update(result.marks(), descs.isEmpty() ? null : descs, time, horizonNs);
                                        yState = target.state();
                                        yHasApp = target.hasAppearance();
                                        boolean fresh = (System.nanoTime() - time <= 200_000_000L);
                                        if (yState == FollowPoint.State.IDLE) {
                                            lock = 0;
                                            overlay.post(AiPreview.this::unlock);
                                        } else if (yState == FollowPoint.State.SEARCHING) {
                                            boolean enteredSearch = (prevState != FollowPoint.State.SEARCHING || lock != 0);
                                            lock = 0;
                                            halfPressed = false;
                                            ySearch = target.predictedBox(time);
                                            if (enteredSearch) {
                                                Log.i("MyA1-NPU", "目标丢失，松开 S1 并搜寻附近同类目标");
                                                lastStatus = 0;
                                                callbacks.onSearching();
                                            }
                                        } else {
                                            yId = target.id();
                                            yFx = target.filteredX();
                                            yFy = target.filteredY();
                                            boolean reacquired = (prevState == FollowPoint.State.SEARCHING || target.justReacquired() || lock == 0);
                                            if (reacquired) {
                                                float sim = target.lastReacquireSimilarity();
                                                Log.i("MyA1-NPU", sim >= 0f
                                                        ? String.format(Locale.US, "重新锁定同类目标 #%d (外观匹配 %.0f%%)", yId, sim * 100f)
                                                        : "重新锁定同类目标 #" + yId);
                                                lock = generation.incrementAndGet();
                                                halfPressed = false;
                                                lastStatus = 0;
                                            }
                                            if (box != null && fresh) {
                                                refreshAfterShutter = false;
                                                callbacks.onFollow(box.x(), box.y(), box.w(), box.h(), time);
                                                emittedAf = true;
                                            } else if ((reacquired || refreshAfterShutter) && fresh) {
                                                var pred = target.predictedBox(time);
                                                if (pred != null) {
                                                    refreshAfterShutter = false;
                                                    callbacks.onFollow(pred.x(), pred.y(), pred.w(), pred.h(), time);
                                                    emittedAf = true;
                                                }
                                            }
                                            needPostAppRefresh = exactIdMatch && (time - lastAppRefreshNs >= 120_000_000L);
                                        }
                                    }
                                }
                                recordInferDuration(System.nanoTime() - inferT0);
                                inferStartNs = 0L;
                                if (!emittedAf) callbacks.onFrameAnalyzed(frame.receivedNs());
                                // Refresh appearance template AFTER AF is already on USB wire (max ~8 Hz)!
                                if (needPostAppRefresh && yId != 0) {
                                    lastAppRefreshNs = time;
                                    var oneDesc = extractDescriptors(frame.image().image, result.marks(), targetLabel, yId);
                                    if (!oneDesc.isEmpty()) {
                                        synchronized (targetLock) {
                                            target.refreshAppearance(result.marks(), oneDesc);
                                        }
                                    }
                                }
                                return new Display(result,descs,null,yState,yId,yFx,yFy,ySearch,yHasApp,time,(System.nanoTime()-time)/1e6);
                            });
                            inferStartNs = 0L;
                            if (!post) callbacks.onFrameAnalyzed(frame.receivedNs());
                            if (post) overlay.postOnAnimation(Run.this::render);
                            if (this==primary && !backupStarted && !runMode.singleLane() && active==Run.this) {
                                backupStarted=true;
                                backup.open();
                            }
                        }
                    }
                } catch (Exception | LinkageError error) {
                    if (frame!=null) callbacks.onFrameAnalyzed(frame.receivedNs());
                    if (frame==null || !order.discardIfLate(frame)) {
                        fail(error,frame);
                        return;
                    }
                } finally {
                    inferStartNs = 0L;
                    if (frame!=null) frame.image().release();
                }
                idle.set(true);
                schedule();
            }

            private void processEdgeTam(LiveOrder.Frame<LiveImage> frame) throws Exception {
                long ticket = selection;
                if (edgeTamTracking && initialized != ticket) {
                    callbacks.onFrameAnalyzed(frame.receivedNs());
                    return;
                }
                synchronized (targetLock) { edgeTam.setSpeed(target.speed()); }
                long time = frame.receivedNs();
                Bitmap bmp = frame.image().image;
                long inferT0 = System.nanoTime();
                inferStartNs = inferT0;
                inferFrameNs = time;
                // AF-FIRST callback: fires directly on NPU worker thread BEFORE overlay painting & mem_enc!
                EdgeTam.AfSink immediateAf = (decision, objLogit, boxW, boxH) -> {
                    recordInferDuration(System.nanoTime() - inferT0);
                    inferStartNs = 0L;
                    if (active != Run.this || ticket != selection || !edgeTamTracking) return;
                    lastResultNs = time;
                    FollowPoint.State prevState = lastEdgeState;
                    FollowPoint.State nextState = decision.state();
                    lastEdgeState = nextState;
                    boolean fresh = (System.nanoTime() - time <= 250_000_000L);
                    boolean emittedAf = false;
                    if (nextState == FollowPoint.State.SEARCHING) {
                        boolean enteredSearch = (prevState != FollowPoint.State.SEARCHING || lock != 0);
                        lock = 0;
                        halfPressed = false;
                        if (enteredSearch) {
                            Log.i("MyA1-NPU", "EdgeTAM 目标遮挡/丢失，松开 S1 并冻结记忆等待重现");
                            lastStatus = 0;
                            callbacks.onSearching();
                        }
                    } else if (nextState == FollowPoint.State.LOCKED) {
                        boolean reacquired = (prevState == FollowPoint.State.SEARCHING || decision.justReacquired() || lock == 0);
                        if (reacquired) {
                            Log.i("MyA1-NPU", String.format(Locale.US,
                                    "EdgeTAM 重新锁定目标 (logit=%+.2f, iou=%.2f)", objLogit, decision.normIou()));
                            lock = generation.incrementAndGet();
                            halfPressed = false;
                            lastStatus = 0;
                        }
                        if ((decision.emitAf() || reacquired || refreshAfterShutter) && fresh) {
                            refreshAfterShutter = false;
                            callbacks.onFollow(decision.afX(), decision.afY(), boxW, boxH, time);
                            emittedAf = true;
                        }
                    }
                    if (!emittedAf) callbacks.onFrameAnalyzed(frame.receivedNs());
                };

                EdgeTam.StepResult step;
                if (edgeTamTracking && initialized == ticket && edgeTam.active()) {
                    step = edgeTam.track(bmp, time, immediateAf, callbacks.returnNs(), callbacks.isTurbo());
                } else {
                    inferStartNs = 0L;
                    step = null;
                    lastEdgeState = FollowPoint.State.IDLE;
                    callbacks.onFrameAnalyzed(frame.receivedNs());
                }
                if (ticket != selection) return;
                final EdgeTam.StepResult finalStep = step;
                boolean post = order.finish(frame, () -> {
                    List<Tracks.Mark> marks = (finalStep != null && finalStep.box() != null)
                            ? List.of(new Tracks.Mark(1, finalStep.box(), List.of()))
                            : List.of();
                    double htp = finalStep != null
                            ? (finalStep.encMs() + finalStep.attnMs() + finalStep.decMs() + finalStep.memMs())
                            : 0.0;
                    Yolo26.Result yr = new Yolo26.Result(marks, htp, bmp.getWidth(), bmp.getHeight(),
                            new String[]{"EdgeTAM"});
                    completed++;
                    return new Display(yr, Collections.emptyMap(), finalStep,
                            FollowPoint.State.IDLE, 0, 0.5f, 0.5f, null, false,
                            time, (System.nanoTime() - time) / 1e6);
                });
                if (post) overlay.post(Run.this::render);
            }

            void fail(Throwable error,LiveOrder.Frame<LiveImage> frame) {
                Log.e("MyA1-NPU","Live View "+(this==primary?"primary":"backup"),error);
                if (this==backup) {
                    // A device may permit only one QNN context. Keep the primary running.
                    release();
                    schedule();
                    return;
                }
                overlay.post(() -> {
                    if (active!=Run.this) return;
                    if (frame!=null && order.discardIfLate(frame)) {
                        idle.set(true);
                        schedule();
                        return;
                    }
                    stop();
                    Toast.makeText(overlay.getContext(),error.toString(),Toast.LENGTH_LONG).show();
                });
            }

            void release() {
                idle.set(false);
                if (pinned) pinned=Yolo26.liveAffinity(false);
                try { if (model!=null) model.close(); }
                catch (Exception e) { Log.e("MyA1-NPU","close",e); }
                finally { model=null; }
                try { if (edgeTam!=null) edgeTam.close(); }
                catch (Exception e) { Log.e("MyA1-NPU","close edgeTam",e); }
                finally { edgeTam=null; }
            }
        }
    }

    void stop() {
        unlock();
        visible=null;
        Run old=active;
        active=null;
        if (old!=null) {
            old.order.close();
            old.primary.executor.execute(old.primary::release);
            old.backup.executor.execute(old.backup::release);
            Log.i("MyA1-NPU","实时识别 "+old.completed+" · 待处理替换 "+old.order.replaced()
                    +" · 丢弃迟到 "+old.order.late());
        }
        lastStatus=0;
        overlay.show(null);
        speedBtn.setVisibility(View.GONE);
        status.setText("AI 追踪 · 关");
    }

    private static String summary(Yolo26.Result r) {
        return String.format(Locale.US,"HTP %.1f ms · %d 目标",r.inferenceMs(),r.marks().size());
    }

    static void addVideoTest(MainActivity activity, View anchor) {
        var pick = activity.registerForActivityResult(new ActivityResultContracts.GetContent(), uri -> {
            if (uri != null) test(activity,uri,false);
        });
        LinearLayout row = new LinearLayout(activity);
        Button check = new Button(activity);
        check.setText("YOLO26 · NPU 自检");
        check.setOnClickListener(v -> test(activity,null,false));
        check.setOnLongClickListener(v -> { test(activity,null,true); return true; });
        Button clip = new Button(activity);
        clip.setText("视频追踪");
        clip.setOnClickListener(v -> pick.launch("video/*"));
        row.addView(check,new LinearLayout.LayoutParams(0,-2,1.5f));
        row.addView(clip,new LinearLayout.LayoutParams(0,-2,1));
        ViewGroup parent = (ViewGroup)anchor.getParent();
        parent.addView(row);
        Button switcher = new Button(activity);
        Button promptBtn = new Button(activity);
        Runnable refreshButtons = () -> {
            Mode cur = Mode.selected(activity);
            switcher.setText("模型 · "+cur.title);
            List<String> ps = YoloeTextEncoder.loadSavedPrompts(activity);
            promptBtn.setText("词表 ("+ps.size()+"/16) · "+YoloeVocab.summarize(ps));
            promptBtn.setVisibility(cur.openVocab ? View.VISIBLE : View.GONE);
        };
        switcher.setOnClickListener(v -> {
            Mode[] modes = Mode.available();
            Mode cur = Mode.selected(activity);
            String[] titles = new String[modes.length];
            int checked = 0;
            for (int i=0; i<modes.length; i++) {
                titles[i]=modes[i].title;
                if (modes[i]==cur) checked=i;
            }
            new android.app.AlertDialog.Builder(activity).setTitle("切换 AI 追踪模型")
                    .setSingleChoiceItems(titles,checked,(dialog,i) -> {
                        activity.getSharedPreferences("npu",0).edit().putString("mode",modes[i].name()).apply();
                        refreshButtons.run();
                        dialog.dismiss();
                    }).show();
        });
        promptBtn.setOnClickListener(v -> showPromptDialog(activity, refreshButtons));
        refreshButtons.run();
        parent.addView(switcher);
        parent.addView(promptBtn);
    }

    private static void showPromptDialog(android.content.Context ctx, Runnable onSaved) {
        List<String> initial = YoloeTextEncoder.loadSavedPrompts(ctx);
        LinkedHashSet<String> picked = new LinkedHashSet<>();
        List<String> extras = new ArrayList<>();
        for (String p : initial) {
            String key = p.trim().toLowerCase(Locale.ROOT);
            if (YoloeVocab.isKnown(key)) picked.add(key);
            else extras.add(p);
        }

        float dp = ctx.getResources().getDisplayMetrics().density;
        LinearLayout root = new LinearLayout(ctx);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setPadding((int)(18*dp), (int)(12*dp), (int)(18*dp), (int)(6*dp));

        TextView counter = new TextView(ctx);
        counter.setTextSize(14f);
        counter.setPadding(0, 0, 0, (int)(6*dp));
        root.addView(counter);

        LinearLayout presetRow = new LinearLayout(ctx);
        EditText extraInput = new EditText(ctx);
        extraInput.setHint("可选：补充词表外自定义英文词，逗号分隔");
        extraInput.setText(String.join(", ", extras));
        extraInput.setSingleLine(true);

        Map<String, Chip> chipMap = new LinkedHashMap<>();
        Runnable updateHeader = () -> {
            int customCount = ClipBpe.parsePrompts(extraInput.getText().toString()).size();
            counter.setText(String.format(Locale.US,
                    "已选 %d / %d（实测高召回中英词表，点选即用）",
                    Math.min(ClipBpe.MAX_PROMPTS, picked.size() + customCount), ClipBpe.MAX_PROMPTS));
        };

        for (YoloeVocab.Preset preset : YoloeVocab.PRESETS) {
            Button b = new Button(ctx);
            b.setText(preset.title());
            b.setAllCaps(false);
            b.setOnClickListener(v -> {
                picked.clear();
                for (Chip c : chipMap.values()) c.setChecked(false);
                for (String en : preset.prompts()) {
                    picked.add(en);
                    Chip c = chipMap.get(en);
                    if (c != null) c.setChecked(true);
                }
                extraInput.setText("");
                updateHeader.run();
            });
            presetRow.addView(b, new LinearLayout.LayoutParams(0, -2, 1f));
        }
        Button clearBtn = new Button(ctx);
        clearBtn.setText("清空");
        clearBtn.setOnClickListener(v -> {
            picked.clear();
            for (Chip c : chipMap.values()) c.setChecked(false);
            extraInput.setText("");
            updateHeader.run();
        });
        presetRow.addView(clearBtn, new LinearLayout.LayoutParams(0, -2, .8f));
        root.addView(presetRow);

        ScrollView scroll = new ScrollView(ctx);
        LinearLayout groupsBox = new LinearLayout(ctx);
        groupsBox.setOrientation(LinearLayout.VERTICAL);
        groupsBox.setPadding(0, (int)(6*dp), 0, (int)(6*dp));
        for (YoloeVocab.Group group : YoloeVocab.GROUPS) {
            TextView heading = new TextView(ctx);
            heading.setText(group.title());
            heading.setTypeface(null, Typeface.BOLD);
            heading.setPadding(0, (int)(8*dp), 0, (int)(4*dp));
            groupsBox.addView(heading);

            ChipGroup cg = new ChipGroup(ctx);
            cg.setChipSpacingHorizontal((int)(6*dp));
            cg.setChipSpacingVertical((int)(4*dp));
            for (YoloeVocab.Entry entry : group.entries()) {
                Chip chip = new Chip(ctx);
                chip.setText(entry.zh() + " · " + entry.en());
                chip.setCheckable(true);
                chip.setChecked(picked.contains(entry.en()));
                chip.setOnClickListener(v -> {
                    if (chip.isChecked()) {
                        int customCount = ClipBpe.parsePrompts(extraInput.getText().toString()).size();
                        if (picked.size() + customCount >= ClipBpe.MAX_PROMPTS) {
                            chip.setChecked(false);
                            Toast.makeText(ctx, "最多选择 16 个目标词", Toast.LENGTH_SHORT).show();
                            return;
                        }
                        picked.add(entry.en());
                    } else {
                        picked.remove(entry.en());
                    }
                    updateHeader.run();
                });
                chipMap.put(entry.en(), chip);
                cg.addView(chip);
            }
            groupsBox.addView(cg);
        }
        scroll.addView(groupsBox);
        root.addView(scroll, new LinearLayout.LayoutParams(-1, (int)(320*dp)));
        root.addView(extraInput);
        updateHeader.run();

        new android.app.AlertDialog.Builder(ctx)
                .setTitle("YOLOE 中英词表选择")
                .setView(root)
                .setPositiveButton("应用", (d, w) -> {
                    List<String> combined = new ArrayList<>(picked);
                    for (String ex : ClipBpe.parsePrompts(extraInput.getText().toString())) {
                        if (combined.size() >= ClipBpe.MAX_PROMPTS) break;
                        if (!combined.contains(ex)) combined.add(ex);
                    }
                    if (combined.isEmpty()) {
                        Toast.makeText(ctx, "至少保留 1 个目标词", Toast.LENGTH_SHORT).show();
                        return;
                    }
                    YoloeTextEncoder.savePrompts(ctx, String.join(", ", combined));
                    if (onSaved != null) onSaved.run();
                })
                .setNegativeButton("取消", null)
                .show();
    }

    private static void test(MainActivity a, Uri uri, boolean paced) {
        Mode mode = Mode.selected(a);
        Dialog dialog = new Dialog(a,android.R.style.Theme_Material_NoActionBar_Fullscreen);
        FrameLayout root = new FrameLayout(a);
        ImageView image = new ImageView(a);
        image.setScaleType(ImageView.ScaleType.FIT_CENTER);
        TrackView overlay = new TrackView(a);
        TextView status = new TextView(a);
        status.setTextColor(Color.WHITE);
        status.setBackgroundColor(0xcc111111);
        status.setPadding(32,24,32,24);
        status.setText("正在初始化 AI 模型 · QNN HTP");
        Button back = new Button(a);
        back.setText("关闭");
        back.setOnClickListener(v -> dialog.dismiss());
        root.addView(image);
        root.addView(overlay);
        root.addView(status,new FrameLayout.LayoutParams(-1,-2,Gravity.TOP));
        if (mode.openVocab) {
            Button editPrompts = new Button(a);
            editPrompts.setText("改词");
            editPrompts.setOnClickListener(v -> showPromptDialog(a, null));
            root.addView(editPrompts, new FrameLayout.LayoutParams(-2, -2, Gravity.BOTTOM | Gravity.START));
        }
        root.addView(back,new FrameLayout.LayoutParams(-2,-2,Gravity.BOTTOM|Gravity.END));
        AtomicBoolean cancelled = new AtomicBoolean();
        dialog.setOnDismissListener(d -> cancelled.set(true));
        dialog.setContentView(root);
        dialog.show();
        WORKER.execute(() -> {
            if (mode.isEdgeTam() && uri == null) {
                runEdgeTamBenchmark(a, mode, image, overlay, status, cancelled);
                return;
            }
            try (Yolo26 yolo = new Yolo26(a,mode.asset); MediaMetadataRetriever video = new MediaMetadataRetriever()) {
                Bitmap sample = null;
                long duration = paced ? 3600*50L : 6400;
                if (uri != null) {
                    video.setDataSource(a,uri);
                    duration = Long.parseLong(video.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION));
                } else {
                    try (InputStream in = a.getAssets().open("bus.jpg")) {
                        sample = BitmapFactory.decodeStream(in);
                    }
                }
                List<Double> timings = new ArrayList<>();
                List<Double> pipeline = new ArrayList<>();
                Set<Integer> busIds = new HashSet<>();
                int busFrames = 0;
                Paint paint = new Paint(Paint.FILTER_BITMAP_FLAG);
                Bitmap scratch = paced ? Bitmap.createBitmap(1024,680,Bitmap.Config.ARGB_8888) : null;
                long start = SystemClock.elapsedRealtime();
                long origin = System.nanoTime();
                int frames = 0;
                for (long t=0; t<duration && !cancelled.get(); t+=50) {
                    Bitmap frame;
                    if (uri == null) {
                        // Synthetic pan. Keep the whole photo visible to measure track continuity.
                        if (paced) {
                            long wait = origin + frames*1000000000L/120 - System.nanoTime();
                            if (wait>0) java.util.concurrent.locks.LockSupport.parkNanos(wait);
                        }
                        frame = paced ? scratch : Bitmap.createBitmap(1024,680,Bitmap.Config.ARGB_8888);
                        Canvas c = new Canvas(frame);
                        c.drawColor(Color.DKGRAY);
                        float x = 257 + 220*(float)Math.sin(2*Math.PI*frames/128);
                        c.drawBitmap(sample,null,new RectF(x,0,x+510,680),paint);
                    } else {
                        frame = video.getScaledFrameAtTime(t*1000,
                                MediaMetadataRetriever.OPTION_CLOSEST,1280,1280);
                    }
                    if (frame==null) continue;
                    long before = System.nanoTime();
                    Yolo26.Result r = yolo.detect(frame,paced ? frames*1000L/120 : t);
                    double total = (System.nanoTime()-before)/1e6;
                    if (uri==null) {
                        for (Tracks.Mark m : r.marks()) {
                            String[] lbls = r.labels();
                            boolean isBus = lbls != null
                                    ? (m.box().label() < lbls.length && "bus".equalsIgnoreCase(lbls[m.box().label()]))
                                    : (m.box().label() == 5);
                            if (isBus) {
                                busIds.add(m.id());
                                busFrames++;
                                break;
                            }
                        }
                    }
                    frames++;
                    if (frames>8 && uri==null) {
                        timings.add(r.inferenceMs());
                        pipeline.add(total);
                    }
                    if (paced && frames%30==0) {
                        String progress = "120 Hz 模拟输入 · "+frames+" / 3600";
                        a.runOnUiThread(() -> status.setText(progress));
                    } else if (!paced && (uri!=null || frames%2==0)) {
                        String label = mode.title+" · "+summary(r)+" · "+frames+" 帧";
                        a.runOnUiThread(() -> {
                            if (cancelled.get()) return;
                            image.setImageBitmap(frame);
                            overlay.show(r);
                            status.setText(label);
                        });
                    }
                    if (uri!=null) SystemClock.sleep(Math.max(0,start+t+50-SystemClock.elapsedRealtime()));
                }
                if (cancelled.get()) return;
                if (frames==0) throw new IllegalStateException("无法解码视频");
                Collections.sort(timings);
                Collections.sort(pipeline);
                int n=timings.size(), median=(n-1)/2, p95=(int)Math.ceil(n*.95)-1;
                String stats = n==0 ? "视频追踪完成" : String.format(Locale.US,
                        "HTP · %d 次推理 P50 %.2f ms / P95 %.2f ms\n整帧处理 P50 %.2f ms / P95 %.2f ms · 公交车 %d/%d 帧 · %d 个 ID",
                        n,timings.get(median),timings.get(p95),pipeline.get(median),pipeline.get(p95),busFrames,frames,busIds.size());
                if (paced) stats += String.format(Locale.US,"\n耗时 %.2f 秒 · 整帧超过 8.33 ms 共 %d 次（预热后）",
                        (System.nanoTime()-origin)/1e9,pipeline.stream().filter(t -> t>1000.0/120).count());
                String display = stats;
                Log.i("MyA1-NPU",mode.title+" "+stats);
                a.runOnUiThread(() -> status.append("\n"+display));
            } catch (Exception | LinkageError e) {
                Log.e("MyA1-NPU","test",e);
                a.runOnUiThread(() -> status.setText("测试失败 · "+e));
            }
        });
    }

    private static void runEdgeTamBenchmark(MainActivity a, Mode mode, ImageView image, TrackView overlay,
                                            TextView status, AtomicBoolean cancelled) {
        try (EdgeTam tam = new EdgeTam(a, mode.asset)) {
            Bitmap sample;
            try (InputStream in = a.getAssets().open("bus.jpg")) {
                sample = BitmapFactory.decodeStream(in);
            }
            Paint paint = new Paint(Paint.FILTER_BITMAP_FLAG);
            List<Double> htpTimes = new ArrayList<>();
            List<Double> totals = new ArrayList<>();
            double sumEnc = 0, sumAttn = 0, sumDec = 0, sumMem = 0;
            int visibleFrames = 0;
            int totalFrames = 64;
            EdgeTam.StepResult lastStep = null;

            for (int f = 0; f < totalFrames && !cancelled.get(); f++) {
                Bitmap frame = Bitmap.createBitmap(1024, 680, Bitmap.Config.ARGB_8888);
                Canvas c = new Canvas(frame);
                c.drawColor(Color.DKGRAY);
                float x = 257 + 220 * (float) Math.sin(2 * Math.PI * f / 64.0);
                c.drawBitmap(sample, null, new RectF(x, 0, x + 510, 680), paint);

                long ts = f * 33_333_333L;
                EdgeTam.StepResult step = (f == 0)
                        ? tam.initClick(frame, 0.48f, 0.52f, ts)
                        : tam.track(frame, ts);
                lastStep = step;
                if (step.visible()) visibleFrames++;
                double htp = step.encMs() + step.attnMs() + step.decMs() + step.memMs();
                if (f >= 4) {
                    htpTimes.add(htp);
                    totals.add(step.totalMs());
                    sumEnc += step.encMs();
                    sumAttn += step.attnMs();
                    sumDec += step.decMs();
                    sumMem += step.memMs();
                }
                if (f % 2 == 0) {
                    List<Tracks.Mark> marks = step.box() != null
                            ? List.of(new Tracks.Mark(1, step.box(), List.of()))
                            : List.of();
                    Yolo26.Result yr = new Yolo26.Result(marks, htp, 1024, 680, new String[]{"EdgeTAM"});
                    Bitmap mask = step.maskOverlay();
                    String lbl = String.format(Locale.US,
                            "%s · HTP %.1f ms · 整帧 %.1f ms · logit %+.1f · %d/%d 帧",
                            mode.shortTitle, htp, step.totalMs(), step.objLogit(), f + 1, totalFrames);
                    a.runOnUiThread(() -> {
                        if (cancelled.get()) return;
                        image.setImageBitmap(frame);
                        overlay.mask(mask);
                        overlay.select(step.visible() ? 1 : 0);
                        if (step.visible()) overlay.filterPoint(step.filteredX(), step.filteredY());
                        overlay.show(yr);
                        status.setText(lbl);
                    });
                }
            }
            if (cancelled.get()) return;
            Collections.sort(htpTimes);
            Collections.sort(totals);
            int n = htpTimes.size(), med = (n - 1) / 2, p95 = (int) Math.ceil(n * 0.95) - 1;
            String stats = String.format(Locale.US,
                    "%s HTP · %d 帧 P50 %.2f ms / P95 %.2f ms (E%.1f+A%.1f+D%.1f+M%.1f)\n"
                            + "整帧 P50 %.2f ms / P95 %.2f ms · 锁定 %d/%d 帧 · RAM %d / DRM %d",
                    mode.shortTitle, n, htpTimes.get(med), htpTimes.get(p95),
                    sumEnc / n, sumAttn / n, sumDec / n, sumMem / n,
                    totals.get(med), totals.get(p95),
                    visibleFrames, totalFrames,
                    lastStep != null ? lastStep.ramUpdates() : 0,
                    lastStep != null ? lastStep.drmUpdates() : 0);
            Log.i("MyA1-NPU", stats);
            a.runOnUiThread(() -> status.append("\n" + stats));
        } catch (Exception | LinkageError e) {
            Log.e("MyA1-NPU", "EdgeTAM test", e);
            a.runOnUiThread(() -> status.setText("EdgeTAM 测试失败 · " + e));
        }
    }
}
