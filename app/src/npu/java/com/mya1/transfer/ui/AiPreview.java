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
import com.mya1.transfer.databinding.ActivityRemoteLiveViewBinding;
import java.io.InputStream;
import java.util.*;
import java.util.concurrent.*;
import java.util.concurrent.atomic.AtomicBoolean;

final class AiPreview {
    private static final ExecutorService WORKER = Executors.newSingleThreadExecutor();
    private enum Mode {
        YOLOE("YOLOE-26s · 自由词开放检测", "yoloe26s_qnn.onnx"),
        FAST("26n · 混合 INT8", "head.onnx"),
        SMALL("26s · 混合 INT8 · 低延迟", "head_s.onnx"),
        CENTER("26s · 中心极速 480×320 · 半采样", "center_s.onnx"),
        MEDIUM("26m · 混合 INT8 · 高召回", "head_m.onnx"),
        SMALL16("26s · W8A16", "yolo26s_qnn.onnx"),
        ACCURATE("26n · W8A16", "yolo26n_qnn.onnx"),
        EXPERIMENTAL("26n · 混合 INT4", "lite4.onnx");

        final String title, asset;
        Mode(String title, String asset) { this.title = title; this.asset = asset; }

        static Mode selected(android.content.Context c) {
            String key = c.getSharedPreferences("npu",0).getString("mode","");
            for (Mode mode : values()) if (mode.name().equals(key)) return mode;
            return SMALL;
        }
    }

    private final ActivityRemoteLiveViewBinding ui;
    private final TrackView overlay;
    private final Mode mode;
    private final TextView status;
    private static final ExecutorService SECOND = Executors.newSingleThreadExecutor();
    private volatile Run active;
    private record Display(Yolo26.Result result,long receivedNs,double elapsedMs) {}
    private long lastStatus;
    // Measured on the OPD2413 only. Leave the NPU, resize helper, UI and USB
    // threads under system scheduling. Pin after model/helper creation.
    private static final boolean SHARE_CPU = "OPD2413".equals(android.os.Build.MODEL)
            && "SM8750P".equals(android.os.Build.SOC_MODEL);
    private boolean decoderPinned; // Decoder thread only.

    AiPreview(ActivityRemoteLiveViewBinding binding) {
        ui = binding;
        mode = Mode.selected(ui.getRoot().getContext());
        overlay = new TrackView(ui.getRoot().getContext());
        ui.viewfinderContainer.addView(overlay,1);
        status = new TextView(overlay.getContext());
        status.setBackgroundColor(0xbb000000);
        status.setTextColor(Color.WHITE);
        status.setPadding(18,12,18,12);
        ui.viewfinderContainer.addView(status,new FrameLayout.LayoutParams(-2,-2,Gravity.END|Gravity.CENTER_VERTICAL));
        stop();
        status.setOnClickListener(v -> {
            if (active!=null) stop();
            else {
                active=new Run();
                active.primary.open();
                status.setText("HTP 加载中…");
            }
        });
        status.setOnLongClickListener(v -> {
            if (mode == Mode.YOLOE) {
                showPromptDialog(overlay.getContext(), null);
                return true;
            }
            return false;
        });
        ui.imgLiveView.getViewTreeObserver().addOnPreDrawListener(() -> {
            overlay.setScaleX(ui.imgLiveView.getScaleX());
            overlay.setScaleY(ui.imgLiveView.getScaleY());
            return true;
        });
    }

    boolean halfPreview() { return active!=null && mode == Mode.CENTER; }

    void offer(Bitmap image, long receivedNs) {
        Run run=active;
        boolean share=run!=null && run.primary.pinned;
        if (share || decoderPinned) decoderPinned=Yolo26.liveAffinity(share);
        if (run!=null && run.order.offer(image,receivedNs)) run.schedule();
    }

    private final class Run {
        final LiveOrder<Bitmap,Display> order=new LiveOrder<>(System.nanoTime());
        final Tracks tracker=new Tracks(mode == Mode.YOLOE ? .28f : .4f);
        final Lane primary=new Lane(WORKER);
        final Lane backup=new Lane(SECOND);
        final android.content.Context context=overlay.getContext().getApplicationContext();
        String[] lastLabels;
        boolean backupStarted;
        int completed;

        void schedule() {
            if (active!=this || !order.pending()) return;
            if (!primary.submit()) backup.submit();
        }

        void render() {
            if (active!=this) return;
            Display current=order.poll();
            if (current==null) return;
            overlay.show(current.result());
            if (current.receivedNs()-lastStatus>=250_000_000L || lastStatus==0) {
                status.setText(summary(current.result())+String.format(Locale.US,
                        "\n收帧至识别 %.1f ms",current.elapsedMs()));
                lastStatus=current.receivedNs();
            }
        }

        final class Lane {
            final ExecutorService executor;
            final AtomicBoolean idle=new AtomicBoolean();
            volatile boolean pinned;
            Yolo26 model; // Constructed, used and released on this lane only.

            Lane(ExecutorService executor) { this.executor=executor; }

            void open() {
                executor.execute(() -> {
                    if (active!=Run.this) return;
                    try {
                        model=new Yolo26(context,mode.asset);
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
                        var detection=model.infer(frame.image(),() -> order.discardIfLate(frame));
                        boolean post=detection!=null && order.finish(frame,() -> {
                            long time=frame.receivedNs();
                            if (!Arrays.equals(lastLabels, detection.labels())) {
                                tracker.reset();
                                lastLabels = detection.labels();
                            }
                            var result=detection.track(tracker,time/1_000_000L);
                            completed++;
                            return new Display(result,time,(System.nanoTime()-time)/1e6);
                        });
                        if (post) overlay.postOnAnimation(Run.this::render);
                        if (this==primary && !backupStarted && active==Run.this) {
                            backupStarted=true;
                            backup.open();
                        }
                    }
                } catch (Exception | LinkageError error) {
                    if (frame==null || !order.discardIfLate(frame)) {
                        fail(error,frame);
                        return;
                    }
                }
                idle.set(true);
                schedule();
            }

            void fail(Throwable error,LiveOrder.Frame<Bitmap> frame) {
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
            }
        }
    }

    void stop() {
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
            promptBtn.setVisibility(cur == Mode.YOLOE ? View.VISIBLE : View.GONE);
        };
        switcher.setOnClickListener(v -> {
            Mode[] modes = Mode.values();
            String[] titles = new String[modes.length];
            for (int i=0; i<modes.length; i++) titles[i]=modes[i].title;
            new android.app.AlertDialog.Builder(activity).setTitle("YOLO26 / YOLOE-26 · 640 × 448")
                    .setSingleChoiceItems(titles,Mode.selected(activity).ordinal(),(dialog,i) -> {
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
                .setTitle("YOLOE-26s 中英词表选择")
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
        status.setText("正在初始化 YOLO26 · HTP v79");
        Button back = new Button(a);
        back.setText("关闭");
        back.setOnClickListener(v -> dialog.dismiss());
        root.addView(image);
        root.addView(overlay);
        root.addView(status,new FrameLayout.LayoutParams(-1,-2,Gravity.TOP));
        if (mode == Mode.YOLOE) {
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
}
