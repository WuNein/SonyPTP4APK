package com.mya1.transfer.ui;

import android.annotation.SuppressLint;
import android.content.Intent;
import android.content.pm.ActivityInfo;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Matrix;
import android.graphics.RectF;
import android.graphics.drawable.Drawable;
import android.os.Bundle;
import android.os.SystemClock;
import java.util.concurrent.atomic.AtomicReference;
import com.mya1.transfer.ptp.LiveViewBuffer;
import android.view.MotionEvent;
import android.view.View;
import android.view.WindowManager;
import android.widget.ImageView;
import android.widget.Toast;

import androidx.annotation.Nullable;
import androidx.appcompat.app.AppCompatActivity;
import androidx.core.view.WindowCompat;
import androidx.core.view.WindowInsetsCompat;
import androidx.core.view.WindowInsetsControllerCompat;

import com.google.android.material.chip.Chip;
import com.mya1.transfer.MyA1Application;
import com.mya1.transfer.databinding.ActivityRemoteLiveViewBinding;
import com.mya1.transfer.ptp.SonyRemoteControl;
import com.mya1.transfer.ptp.TurboBridgeProtocol;
import com.mya1.transfer.ptp.TurboYuv;

import java.util.Locale;

/**
 * Fullscreen Landscape Sony A1 Live View Monitor & Remote Control.
 *
 * Features:
 * - Defaults to sensorLandscape for ergonomic pro monitor framing (with 1-tap portrait toggle).
 * - Tap anywhere on the Live View image to move AF point / Touch Focus (0xD2DC / 0xD2E4)
 *   with exact image-rect coordinate mapping and animated corner-bracket reticle!
 * - Native unscaled ARGB_8888 JPEG decoding + 1x / 2x digital focus-check zoom toggle.
 * - Live HUD for Shutter, Aperture, ISO, EV, Focus Mode, Focus Area (0xD22C), Battery, REC.
 */
public final class RemoteLiveViewActivity extends AppCompatActivity {
    private volatile OpticalClock optical;

    private void stopOpticalClock() {
        OpticalClock clock = optical;
        optical = null;
        if (clock != null) {
            ((android.view.ViewGroup) clock.getParent()).removeView(clock);
            clock.close();
        }
    }
    public static final String EXTRA_CAPTURED_ANY = "captured_any";

    private ActivityRemoteLiveViewBinding binding;
    private MyA1Application app;

    private volatile LiveSession session;
    private volatile boolean hudDirty;
    private volatile SonyRemoteControl.CameraHud latestHud;
    private volatile long cachedFocusArea;
    private volatile RectF cachedImageRect;

    private int activePickerPropCode = 0;
    private AiPreview aiPreview;
    private volatile boolean zoomed2x = false;
    private boolean portraitMode = false;
    private boolean capturedAny = false;

    private final Runnable onPhysicalUsbDetached = () -> {
        stopLiveViewLoop();
        Toast.makeText(this, "USB 相机已物理断开，已释放连接", Toast.LENGTH_SHORT).show();
        finishWithResult();
    };

    @SuppressLint("ClickableViewAccessibility")
    @Override
    protected void onCreate(@Nullable Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        binding = ActivityRemoteLiveViewBinding.inflate(getLayoutInflater());
        setContentView(binding.getRoot());
        if (com.mya1.transfer.BuildConfig.DEBUG) {
            binding.txtLiveRes.setOnLongClickListener(v -> {
                if (optical == null) {
                    OpticalClock clock = new OpticalClock(this);
                    clock.setOnLongClickListener(overlay -> {
                        stopOpticalClock();
                        return true;
                    });
                    optical = clock;
                }
                return true;
            });
        }
        binding.txtLiveRes.setOnClickListener(v -> {
            LiveSession live = session;
            if (live != null && live.turboActive) {
                live.toggleTurboResolution();
            }
        });
        aiPreview = new AiPreview(binding, new AiPreview.Callbacks() {
            @Override public void onFollow(float x, float y, float boxW, float boxH, long receivedNs) {
                followTarget(x, y, boxW, boxH, receivedNs);
            }
            @Override public long returnNs() {
                LiveSession live = session;
                if (live == null) return 4_000_000L;
                return live.turboActive && pureSpotArea(cachedFocusArea)
                        ? live.spotLatency.returnNs : live.latency.returnNs;
            }
            @Override public boolean isTurbo() {
                LiveSession live = session;
                return live != null && live.turboActive;
            }
            @Override public boolean quickSpot() {
                return isTurbo() && pureSpotArea(cachedFocusArea);
            }
            @Override public void onSearching() {
                wakeTrackingSync();
                runOnUiThread(binding.focusReticle::clearFocusPoint);
            }
            @Override public void onUnlocked() {
                wakeTrackingSync();
                runOnUiThread(() -> {
                    binding.focusReticle.clearFocusPoint();
                    binding.btnZoneCancel.setVisibility(View.GONE);
                });
            }
            @Override public void onFrameAnalyzed(long receivedNs) {
                LiveSession live = session;
                if (live != null) live.commands.signalAiDone(receivedNs);
            }
        });
        app = (MyA1Application) getApplication();

        hideSystemBars();

        if (!app.getPtpTransport().supportsLiveViewRemote()) {
            Toast.makeText(this, "请先在 Sony「遥控拍摄 (PC Remote)」模式下连接相机", Toast.LENGTH_LONG).show();
            finish();
            return;
        }
        app.addUsbDetachListener(onPhysicalUsbDetached);

        binding.btnRemoteBack.setOnClickListener(v -> finishWithResult());
        binding.btnHudShutter.setOnClickListener(v -> togglePropPicker(SonyRemoteControl.PROP_SHUTTER_SPEED));
        binding.btnHudAperture.setOnClickListener(v -> togglePropPicker(SonyRemoteControl.PROP_F_NUMBER));
        binding.btnHudIso.setOnClickListener(v -> togglePropPicker(SonyRemoteControl.PROP_ISO));
        binding.btnHudEv.setOnClickListener(v -> togglePropPicker(SonyRemoteControl.PROP_EXPOSURE_BIAS));
        binding.txtRemoteFocusMode.setOnClickListener(v -> togglePropPicker(SonyRemoteControl.PROP_FOCUS_MODE));
        binding.txtRemoteFocusArea.setOnClickListener(v -> {
            SonyRemoteControl.CameraHud hud = latestHud;
            SonyRemoteControl.ExtProp areaProp = hud != null ? hud.getFocusAreaProp() : null;
            togglePropPicker(areaProp != null ? areaProp.code : SonyRemoteControl.PROP_FOCUS_AREA_V3);
        });

        binding.txtRemoteZoomToggle.setOnClickListener(v -> {
            zoomed2x = !zoomed2x;
            binding.txtRemoteZoomToggle.setText(zoomed2x ? "2×" : "1×");
            binding.imgLiveView.setScaleX(zoomed2x ? 2.0f : 1.0f);
            binding.imgLiveView.setScaleY(zoomed2x ? 2.0f : 1.0f);
            binding.focusReticle.setScaleX(binding.imgLiveView.getScaleX());
            binding.focusReticle.setScaleY(binding.imgLiveView.getScaleY());
        });

        binding.txtRemoteRotate.setOnClickListener(v -> {
            portraitMode = !portraitMode;
            setRequestedOrientation(portraitMode
                    ? ActivityInfo.SCREEN_ORIENTATION_SENSOR_PORTRAIT
                    : ActivityInfo.SCREEN_ORIENTATION_SENSOR_LANDSCAPE);
            binding.txtRemoteRotate.setText(portraitMode ? "横屏" : "竖屏");
        });

        // Tap-to-Focus directly on the viewfinder image!
        binding.imgLiveView.setOnTouchListener((v, event) -> {
            if (event.getActionMasked() == MotionEvent.ACTION_DOWN) {
                handleViewfinderTap(event.getX(), event.getY());
            }
            return true;
        });

        binding.btnRemoteAf.setOnClickListener(v -> {
            LiveSession live = session;
            if (live == null) return;
            live.commands.add(() -> {
                try {
                    if (live.tracking.held()) return;
                    app.getPtpTransport().triggerAutofocusPulse(live::holdWithPreview);
                } catch (Exception err) {
                    runOnUiThread(() -> Toast.makeText(this, "对焦失败：" + err.getMessage(), Toast.LENGTH_SHORT).show());
                }
            });
        });

        binding.btnRemoteShutter.setOnClickListener(v -> {
            LiveSession capturedSession = session;
            if (capturedSession==null) return;
            binding.shutterFlashOverlay.setAlpha(0.75f);
            binding.shutterFlashOverlay.animate().alpha(0f).setDuration(200).start();
            enqueue(() -> {
                try {
                    capturedSession.placed = 0;
                    capturedSession.tracking.sync(0);
                    app.getPtpTransport().triggerShutterCapture();
                    capturedAny = true;
                    runOnUiThread(() -> { if (session == capturedSession) aiPreview.requestFollowRefresh(); });
                } catch (Exception err) {
                    runOnUiThread(() -> Toast.makeText(this, "拍摄失败：" + err.getMessage(), Toast.LENGTH_SHORT).show());
                }
            });
        });

        binding.btnRemoteRec.setOnClickListener(v -> enqueue(() -> {
            try {
                app.getPtpTransport().toggleMovieRecording();
                hudDirty = true;
            } catch (Exception err) {
                runOnUiThread(() -> Toast.makeText(this, "录像切换失败：" + err.getMessage(), Toast.LENGTH_SHORT).show());
            }
        }));

        // 1-tap RemoteTouch Cancel / AF Re-Center (0xD2E5)
        binding.btnZoneCancel.setOnClickListener(v -> {
            aiPreview.unlock();
            sendFocus(true,0,0,0,0,0);
        });
    }

    private void enqueue(Runnable command) {
        LiveSession live = session;
        if (live != null) live.commands.add(command);
    }

    private void wakeTrackingSync() {
        LiveSession live = session;
        if (live != null) live.commands.wake();
    }

    @Override
    protected void onResume() {
        super.onResume();
        hideSystemBars();
        startLiveViewLoop();
    }

    @Override
    protected void onPause() {
        stopOpticalClock();
        aiPreview.stop();
        stopLiveViewLoop();
        super.onPause();
    }

    @Override
    protected void onDestroy() {
        if (app != null) {
            app.removeUsbDetachListener(onPhysicalUsbDetached);
        }
        stopLiveViewLoop();
        super.onDestroy();
    }

    @Override
    public void onBackPressed() {
        finishWithResult();
    }

    private void finishWithResult() {
        Intent data = new Intent();
        data.putExtra(EXTRA_CAPTURED_ANY, capturedAny);
        setResult(RESULT_OK, data);
        finish();
    }

    private void hideSystemBars() {
        WindowCompat.setDecorFitsSystemWindows(getWindow(), false);
        if (android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.P) {
            WindowManager.LayoutParams lp = getWindow().getAttributes();
            lp.layoutInDisplayCutoutMode = android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.R
                    ? WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_ALWAYS
                    : WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES;
            getWindow().setAttributes(lp);
        }
        WindowInsetsControllerCompat controller =
                WindowCompat.getInsetsController(getWindow(), getWindow().getDecorView());
        if (controller != null) {
            controller.setSystemBarsBehavior(
                    WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE);
            controller.hide(WindowInsetsCompat.Type.systemBars());
        }
    }

    /**
     * Maps a tap inside imgLiveView to exact normalized (0..1, 0..1) coordinates inside the
     * rendered Live View frame (ignoring black letterbox margins) and dispatches Touch AF.
     */
    private void handleViewfinderTap(float touchX, float touchY) {
        if (binding.remotePickerScroll.getVisibility() == View.VISIBLE) {
            binding.remotePickerScroll.setVisibility(View.GONE);
            activePickerPropCode = 0;
            return;
        }
        RectF imgRect = computeDisplayedImageRect(binding.imgLiveView);
        if (imgRect == null || !imgRect.contains(touchX, touchY)) return;

        float clampedX = Math.max(imgRect.left, Math.min(imgRect.right, touchX));
        float clampedY = Math.max(imgRect.top, Math.min(imgRect.bottom, touchY));
        float normX = (clampedX - imgRect.left) / imgRect.width();
        float normY = (clampedY - imgRect.top) / imgRect.height();

        binding.txtTouchHint.setVisibility(View.GONE);

        SonyRemoteControl.CameraHud hud = latestHud;
        SonyRemoteControl.ExtProp areaProp = hud != null ? hud.getFocusAreaProp() : null;
        long activeArea = areaProp != null ? areaProp.currentValue : 0L;

        aiPreview.unlock();
        binding.focusReticle.showFocusPoint(clampedX, clampedY, false);
        LiveSession live = session;
        if (allowAiTrack(live, activeArea) && live!=null && aiPreview.select(normX,normY,live.displayed)) return;
        sendFocus(false,normX,normY,activeArea,clampedX,clampedY);
    }

    private static boolean pureSpotArea(long area) {
        return area >= 0x101 && area <= 0x104;
    }

    private static boolean trackingNonSpotArea(long area) {
        return area == 0x201 || area == 0x202 || area == 0x203;
    }

    private static boolean trackingSpotArea(long area) {
        return area >= 0x204 && area <= 0x207;
    }

    private static boolean spotArea(long area) {
        return pureSpotArea(area) || trackingSpotArea(area);
    }

    private static boolean allowAiTrack(LiveSession live, long area) {
        return spotArea(area) || (live != null && live.turboActive);
    }

    private void followTarget(float x, float y, float boxW, float boxH, long receivedNs) {
        long area = cachedFocusArea;
        LiveSession live = session;
        if (!allowAiTrack(live, area) || optical != null) {
            runOnUiThread(aiPreview::unlock);
            return;
        }
        RectF r = cachedImageRect;
        float vx = r != null ? r.left + x * r.width() : -1f;
        float vy = r != null ? r.top + y * r.height() : -1f;
        // Steady-state CP 120 Hz AF (Tracking:Wide / Wide / Zone): piggyback directly onto the
        // next 0x92F0 H_MONI command packet (ZERO extra USB transaction, ZERO FPS drop!).
        long lock = aiPreview.lockToken();
        if (live.canPiggybackCpAf(area, lock)) {
            live.submitPiggybackAf(x, y, boxW, boxH, vx, vy, lock, receivedNs);
            return;
        }
        sendFocus(false, x, y, boxW, boxH, area, vx, vy, receivedNs);
    }

    private void sendFocus(boolean cancel, float x, float y, long area, float viewX, float viewY) {
        sendFocus(cancel, x, y, 0.12f, 0.14f, area, viewX, viewY, 0L);
    }

    private void sendFocus(boolean cancel, float x, float y, float boxW, float boxH,
                           long area, float viewX, float viewY, long receivedNs) {
        LiveSession live = session;
        if (live == null) return;
        long queued = System.nanoTime();
        long lock = aiPreview.lockToken();
        live.commands.focus(cancel,version -> {
            if (lock!=0 && lock!=aiPreview.lockToken()) return;
            if (lock!=0 && live.placed==lock && System.nanoTime()-queued>120_000_000L) return;
            long start = System.nanoTime();
            try {
                boolean firstLock = (lock != 0 && live.placed != lock);
                if (live.placed!=lock) {
                    live.placed=0;
                    live.tracking.sync(0);
                }
                if (cancel) {
                    live.clearPiggybackAf();
                    live.turboCpProposalLive = false;
                    if (live.turboActive) {
                        try {
                            app.getPtpTransport().sendTurboAfProposal(TurboBridgeProtocol.encodeClearProposal());
                        } catch (Exception ignored) { }
                    }
                    app.getPtpTransport().cancelRemoteTouch();
                } else {
                    long dispatch = System.nanoTime();
                    long ack;
                    if (live.turboActive) {
                        ack = live.dispatchTurboAf(x, y, boxW, boxH, area, lock, firstLock, receivedNs);
                    } else {
                        ack = app.getPtpTransport().setTouchFocusPoint(x,y,area);
                    }
                    if (receivedNs != 0) {
                        boolean spot = live.turboActive && pureSpotArea(area);
                        AfLatency timing = spot ? live.spotLatency : live.latency;
                        if (spot) timing.observeSpot(queued - receivedNs);
                        String report = timing.record(receivedNs, queued, dispatch, ack);
                        if (report != null) {
                            if (spot) report = "自由点 0xD2DC · " + report;
                            app.getDiagnosticLog().info("liveview", report);
                            if (live.turboActive) android.util.Log.i("MyA1-Turbo", report);
                        }
                    }
                }
                if (lock!=0 && session==live && lock==aiPreview.lockToken()) {
                    live.placed=lock;
                    live.syncTracking();
                }
                runOnUiThread(() -> {
                    if (session != live || !live.commands.current(version) || lock!=aiPreview.lockToken()) return;
                    if (cancel) {
                        binding.focusReticle.clearFocusPoint();
                    } else {
                        float rx = viewX, ry = viewY;
                        if (rx < 0f || ry < 0f) {
                            RectF rect = computeDisplayedImageRect(binding.imgLiveView);
                            cachedImageRect = rect;
                            if (rect != null) {
                                rx = rect.left + x * rect.width();
                                ry = rect.top + y * rect.height();
                            }
                        }
                        if (rx >= 0f && ry >= 0f) binding.focusReticle.showFocusPoint(rx, ry, true);
                    }
                    binding.btnZoneCancel.setVisibility(cancel ? View.GONE : View.VISIBLE);
                });
            } catch (Exception err) {
                live.placed=0;
                live.syncTracking();
                runOnUiThread(() -> {
                    if (session != live || lock!=aiPreview.lockToken()
                            || (lock==0 && !live.commands.current(version))) return;
                    if (!cancel) binding.focusReticle.clearFocusPoint();
                    aiPreview.unlock();
                    Toast.makeText(this,(cancel ? "回中失败：" : "")+err.getMessage(),Toast.LENGTH_SHORT).show();
                });
            } finally {
                app.getDiagnosticLog().info("liveview",String.format(Locale.US,
                        "%s · 排队 %.2f ms · 执行 %.2f ms · 累计合并选点 %d",
                        cancel ? "回中" : "选点",(start-queued)/1e6,(System.nanoTime()-start)/1e6,
                        live.commands.merged()));
            }
        });
    }

    private static RectF computeDisplayedImageRect(ImageView iv) {
        Drawable d = iv.getDrawable();
        if (d == null) return null;
        int dw = d.getIntrinsicWidth();
        int dh = d.getIntrinsicHeight();
        if (dw <= 0 || dh <= 0) return null;
        RectF rect = new RectF(0, 0, dw, dh);
        Matrix m = iv.getImageMatrix();
        if (m != null) {
            m.mapRect(rect);
        }
        return rect;
    }

    private void startLiveViewLoop() {
        if (session != null || !app.getPtpTransport().supportsLiveViewRemote()) return;
        app.getThumbnailLoader().setPaused(true);
        session = new LiveSession();
        session.start();
    }

    private void stopLiveViewLoop() {
        LiveSession old = session;
        session = null;
        binding.focusReticle.clearFocusPoint();
        if (old != null) old.close();
        app.getThumbnailLoader().setPaused(false);
    }

    // A resumed activity gets new buffers and workers. An in-flight USB read from
    // a previous session can complete, but cannot publish to the new session.
    private final class LiveSession {
        final TrackingAf tracking = new TrackingAf(app.getPtpTransport()::setTrackingHalfPress);
        volatile long placed;
        long retryReleaseAt;

        void syncTracking() {
            long token = session==this ? aiPreview.lockToken() : 0;
            if (token!=placed) {
                placed=0;
                clearPiggybackAf();
            }
            if (System.nanoTime()<retryReleaseAt) return;
            boolean before = tracking.held();
            try {
                tracking.sync(placed);
                boolean after = tracking.held();
                if (before && !after && turboActive && turboCpProposalLive) {
                    turboCpProposalLive = false;
                    try {
                        app.getPtpTransport().sendTurboAfProposal(TurboBridgeProtocol.encodeClearProposal());
                    } catch (Exception ignored) { }
                }
                if (before!=after && token!=0)
                    runOnUiThread(() -> { if (session==this) aiPreview.afState(token,after); });
            } catch (Exception error) {
                placed=0;
                retryReleaseAt=System.nanoTime()+200_000_000L;
                app.getDiagnosticLog().warn("remote","AI 跟随半按失败："+error.getMessage());
                runOnUiThread(() -> {
                    if (session!=this || token!=aiPreview.lockToken()) return;
                    aiPreview.unlock();
                    Toast.makeText(RemoteLiveViewActivity.this,"持续 AF 失败："+error.getMessage(),Toast.LENGTH_SHORT).show();
                });
            }
        }

        final LiveCommands commands = new LiveCommands();
        final LiveFrames frames = new LiveFrames();
        final Thread usb = new Thread(this::readLoop, "MyA1-PTP");
        final Thread decoder = new Thread(this::decodeLoop, "MyA1-JPEG");
        final LiveImage.Pool pool = new LiveImage.Pool();
        LiveImage displayed;
        int reused;
        final AtomicReference<LiveImage> latest = new AtomicReference<>();
        long fpsStart = SystemClock.elapsedRealtime();
        int shown;
        int decodedWidth, decodedHeight;
        long usbNanos, waitNanos, decodeNanos;
        int measured, duplicates;
        final long[] jpegTimes = new long[300];
        long jpegBytes;
        long lastImageNs, maxGapNs, windowStartNs;

        void start() {
            decoder.start();
            usb.start();
        }

        void close() {
            frames.close();
            usb.interrupt();
            decoder.interrupt();
            LiveImage dropped = latest.getAndSet(null);
            if (dropped!=null) dropped.release();
        }

        final LiveViewRetry retry = new LiveViewRetry();

        final AfLatency latency = new AfLatency();
        final AfLatency spotLatency = new AfLatency();
        long lastReceivedNs;

        // Turbo PTP Bridge (0x92F0 H_MONI + 0x92F1 CP Page 1 AF) state
        volatile boolean turboActive;
        volatile int turboMode = TurboBridgeProtocol.MODE_L0;
        int lastMoniSeq;
        int turboEmptyStreak;
        private final long[] turboTimes = new long[8];
        private final TurboBridgeProtocol.FrameHeader[] turboHeaders = new TurboBridgeProtocol.FrameHeader[8];
        private int turboHistPos;
        private volatile TurboBridgeProtocol.FrameHeader latestTurboHeader;
        private final TurboFollow turboFollow = new TurboFollow();
        private float lastTurboBoxW = 0.12f, lastTurboBoxH = 0.14f;
        private long lastProposalNs;
        private long lastTurboAfNs, lastTurboAfLock;
        private volatile boolean turboCpProposalLive;
        // Latest-wins lock-free piggyback AF slot for zero-overhead 0x92F0 params[2..4] delivery
        private final Object pbLockObj = new Object();
        private volatile boolean pbPending;
        private float pbX, pbY, pbBoxW, pbBoxH, pbViewX, pbViewY;
        private long pbLock, pbReceivedNs, pbQueuedNs;

        boolean canPiggybackCpAf(long area, long lock) {
            if (!turboActive || lock == 0L || placed != lock || !turboCpProposalLive) return false;
            TurboBridgeProtocol.FrameHeader hdr = latestTurboHeader;
            boolean rtActiveNow = hdr != null && hdr.isRtActive();
            if (pureSpotArea(area) || (trackingSpotArea(area) && !rtActiveNow)) return false;
            return true;
        }

        void submitPiggybackAf(float x, float y, float boxW, float boxH,
                               float viewX, float viewY, long lock, long receivedNs) {
            synchronized (pbLockObj) {
                pbPending = true;
                pbX = x;
                pbY = y;
                pbBoxW = boxW > 0f ? boxW : 0.12f;
                pbBoxH = boxH > 0f ? boxH : 0.14f;
                pbViewX = viewX;
                pbViewY = viewY;
                pbLock = lock;
                pbReceivedNs = receivedNs;
                pbQueuedNs = System.nanoTime();
            }
            commands.signalAiDone(receivedNs);
        }

        void clearPiggybackAf() {
            synchronized (pbLockObj) {
                pbPending = false;
                pbLock = 0L;
            }
        }

        void toggleTurboResolution() {
            int next = (turboMode == TurboBridgeProtocol.MODE_L0)
                    ? TurboBridgeProtocol.MODE_L1
                    : TurboBridgeProtocol.MODE_L0;
            turboMode = next;
            String msg = next == TurboBridgeProtocol.MODE_L1
                    ? "Turbo 切换 L1 320×213 (极速 90-120Hz)"
                    : "Turbo 切换 L0 640×426 (高清 60-100Hz)";
            Toast.makeText(RemoteLiveViewActivity.this, msg, Toast.LENGTH_SHORT).show();
        }

        private synchronized void rememberTurboHeader(long receivedNs, TurboBridgeProtocol.FrameHeader hdr) {
            latestTurboHeader = hdr;
            int idx = turboHistPos++ & 7;
            turboTimes[idx] = receivedNs;
            turboHeaders[idx] = hdr;
        }

        private synchronized TurboBridgeProtocol.FrameHeader lookupTurboHeader(long receivedNs) {
            if (receivedNs != 0L) {
                for (int i = 0; i < 8; i++) {
                    if (turboTimes[i] == receivedNs && turboHeaders[i] != null) return turboHeaders[i];
                }
            }
            return latestTurboHeader;
        }

        void probeTurbo() {
            TurboBridgeProtocol.FrameHeader hdr = null;
            for (int attempt = 0; attempt < 8 && session == this; attempt++) {
                hdr = app.getPtpTransport().probeTurboBridge();
                if (hdr == null) break; // Stock unmodded camera (0x2005)
                if (hdr.isCpReady()) break;
                try { Thread.sleep(150); } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                    return;
                }
            }
            android.util.Log.i("MyA1-Turbo", "probeTurbo final: " + hdr);
            if (hdr != null && hdr.isCpReady()) {
                turboActive = true;
                turboMode = TurboBridgeProtocol.MODE_L0;
                lastMoniSeq = 0;
                latestTurboHeader = hdr;
                app.getDiagnosticLog().info("liveview", String.format(Locale.US,
                        "Turbo PTP 桥接已启用 (0x92F0/0x92F1) · L0 %dx%d H_MONI + CP 120Hz AF (flags=0x%X)",
                        hdr.width(), hdr.height(), hdr.statusFlags()));
            }
        }

        long dispatchTurboAf(float x, float y, float boxW, float boxH, long area,
                             long lock, boolean firstLock, long receivedNs) throws Exception {
            TurboBridgeProtocol.FrameHeader hdr = lookupTurboHeader(receivedNs);

            // In pure Spot modes (点 S/M/L / 扩展点 0x0101..0x0104) or Tracking:Spot before RT locks:
            // move Sony A1's visible Spot AF frame directly via 0xD2DC so initial lock anchors at (x, y)!
            boolean rtActiveNow = hdr != null && hdr.isRtActive();
            if (pureSpotArea(area) || (trackingSpotArea(area) && !rtActiveNow)) {
                if (turboCpProposalLive) {
                    turboCpProposalLive = false;
                    try {
                        app.getPtpTransport().sendTurboAfProposal(TurboBridgeProtocol.encodeClearProposal());
                    } catch (Exception ignored) { }
                }
                return app.getPtpTransport().setTouchFocusPoint(x, y, area);
            }

            // On initial lock / re-acquire in Tracking:Wide / Tracking:Zone / Tracking:Center (0x0201..0x0203):
            // fire Sony 0xD2E4 (RemoteTouch) ONCE at the exact tapped coordinate so Sony's native 120 Hz
            // STAPLE tracker locks immediately onto THAT object (not frame center), then H8/H9 + H10 guard it!
            if (firstLock && trackingNonSpotArea(area)) {
                try {
                    app.getPtpTransport().setTouchFocusPoint(x, y, area);
                } catch (Exception ignored) { }
            }

            // In Tracking:* / Wide / Zone / Center:
            // inject directly into CP Page 1 (H8-H9 + H10 STAPLE re-anchor/rescue, or H2-H6 Wide).
            int l0w = hdr != null && hdr.width() >= 320
                    ? (hdr.mode() == TurboBridgeProtocol.MODE_L1 ? hdr.width() * 2 : hdr.width()) : 640;
            int l0h = hdr != null && hdr.height() >= 240
                    ? (hdr.mode() == TurboBridgeProtocol.MODE_L1 ? hdr.height() * 2 : hdr.height()) : 426;
            int l1w = l0w / 2;
            int l1h = l0h / 2;

            long nowNs = System.nanoTime();
            turboFollow.observe(lock, receivedNs, x, y);
            float vx = turboFollow.vx(), vy = turboFollow.vy();
            float nbw = boxW > 0f ? boxW : 0.12f;
            float nbh = boxH > 0f ? boxH : 0.14f;
            lastProposalNs = nowNs;
            lastTurboBoxW = nbw;
            lastTurboBoxH = nbh;
            lastTurboAfNs = nowNs;
            lastTurboAfLock = lock;

            int moniSeq = hdr != null ? hdr.moniSeq() : 0;
            long capTick = hdr != null ? hdr.captureTick() : 0L;
            int rtGen = hdr != null ? hdr.rtGen() : 0;
            int rtStockId = hdr != null ? hdr.rtStockId() : 0;
            int trackId = lock != 0L ? (int) ((lock & 0x7FFFFFFFL) | 1L) : 1;

            byte[] payload = TurboBridgeProtocol.encodeAfProposal(
                    true, true, true,
                    moniSeq, capTick,
                    x, y, nbw, nbh,
                    880, TurboBridgeProtocol.TGT_BODY, TurboBridgeProtocol.CLS_HUMAN,
                    vx, vy,
                    l0w, l0h, l1w, l1h,
                    rtGen, rtStockId, trackId);

            long t0 = System.nanoTime();
            TurboBridgeProtocol.AfAck ack = app.getPtpTransport().sendTurboAfProposal(payload);
            long ackNs = System.nanoTime();
            turboCpProposalLive = true;

            int inj = ack.cpInjectedCount();
            if ((inj & 31) == 1 || ack.appliedMode() == 2) {
                app.getDiagnosticLog().info("remote", String.format(Locale.US,
                        "Turbo CP AF 0x92F1 mode=%d inj=%d rt=%d · PTP %.2f ms",
                        ack.appliedMode(), inj, ack.rtActive() ? 1 : 0, (ackNs - t0) / 1e6));
            }
            return ackNs;
        }

        int readFrame(int timeoutMs) throws InterruptedException {
            LiveViewBuffer target = frames.acquire();
            try {
                long start = System.nanoTime();
                if (turboActive) {
                    // Consume any pending CP 120 Hz AF update (or keep-alive) and piggyback it straight
                    // into 0x92F0 params[2..4] so AF delivery costs 0.0 ms extra USB transactions!
                    boolean hasPb = false;
                    float pbXNow = 0f, pbYNow = 0f, pbBwNow = 0.12f, pbBhNow = 0.14f, pbVxNow = -1f, pbVyNow = -1f;
                    long pbLockNow = 0L, pbRecNow = 0L, pbQNow = 0L;
                    synchronized (pbLockObj) {
                        if (pbPending) {
                            pbPending = false;
                            hasPb = true;
                            pbXNow = pbX;
                            pbYNow = pbY;
                            pbBwNow = pbBoxW;
                            pbBhNow = pbBoxH;
                            pbVxNow = pbViewX;
                            pbVyNow = pbViewY;
                            pbLockNow = pbLock;
                            pbRecNow = pbReceivedNs;
                            pbQNow = pbQueuedNs;
                        }
                    }
                    long curLock = session == this ? aiPreview.lockToken() : 0L;
                    if (hasPb && (pbLockNow == 0L || pbLockNow != curLock)) {
                        hasPb = false;
                    }
                    boolean sendKeepAlive = !hasPb && turboCpProposalLive && curLock != 0L
                            && curLock == lastTurboAfLock && lastTurboAfNs != 0L
                            && (start - lastTurboAfNs) >= 16_000_000L;

                    int modeWithFlags = turboMode | TurboBridgeProtocol.MODE_FLAG_SKIP_DUP;
                    long[] params;
                    if (hasPb || sendKeepAlive) {
                        if (hasPb) {
                            turboFollow.observe(curLock, pbRecNow, pbXNow, pbYNow);
                            lastProposalNs = start;
                        }
                        long elapsed = start - lastProposalNs;
                        float ax = hasPb ? pbXNow : turboFollow.holdX(elapsed);
                        float ay = hasPb ? pbYNow : turboFollow.holdY(elapsed);
                        float abw = hasPb ? pbBwNow : lastTurboBoxW;
                        float abh = hasPb ? pbBhNow : lastTurboBoxH;
                        float vx = hasPb ? turboFollow.vx() : 0f;
                        float vy = hasPb ? turboFollow.vy() : 0f;
                        lastTurboBoxW = abw;
                        lastTurboBoxH = abh;
                        lastTurboAfNs = start;
                        lastTurboAfLock = curLock;
                        TurboBridgeProtocol.FrameHeader refHdr = latestTurboHeader;
                        int l0w = refHdr != null && refHdr.width() >= 320
                                ? (refHdr.mode() == TurboBridgeProtocol.MODE_L1 ? refHdr.width() * 2 : refHdr.width()) : 640;
                        int l0h = refHdr != null && refHdr.height() >= 240
                                ? (refHdr.mode() == TurboBridgeProtocol.MODE_L1 ? refHdr.height() * 2 : refHdr.height()) : 426;
                        params = TurboBridgeProtocol.packPiggybackGetParams(
                                modeWithFlags, lastMoniSeq, ax, ay, abw, abh, vx, vy, l0w, l0h,
                                (int) ((curLock & 0x7FFFFFFFL) | 1L));
                    } else {
                        params = new long[]{modeWithFlags & 0xFFFFFFFFL, lastMoniSeq & 0xFFFFFFFFL};
                    }

                    long dispatchNs = System.nanoTime();
                    var slice = app.getPtpTransport().fetchTurboHMoniFrame(
                            target, params, Math.min(timeoutMs, 1500));
                    long doneNs = System.nanoTime();
                    retry.success();

                    if (hasPb) {
                        // 0x92F0 has no separate AF acknowledgement. Measure submission and
                        // the full frame transaction separately from standalone AF commands.
                        if (pbRecNow != 0L) {
                            long waitNs = Math.min(25_000_000L, dispatchNs - pbQNow);
                            latency.returnNs += (waitNs - latency.returnNs) / 8;
                            String report = turboFollow.record(pbRecNow, pbQNow, dispatchNs, doneNs);
                            if (report != null) {
                                app.getDiagnosticLog().info("liveview", report);
                                var h = slice == null ? null : slice.header();
                                android.util.Log.i("MyA1-Turbo", h == null ? report : report + String.format(Locale.US,
                                        " · seq=%d tx=(%.4f,%.4f) RT=%b raw=(%d,%d,%d,%d) inj=%d",
                                        h.moniSeq(), pbXNow, pbYNow, h.isRtActive(), h.rtRawX(), h.rtRawY(),
                                        h.rtRawW(), h.rtRawH(), h.rtAfInj()));
                            }
                        }
                        final float fx = pbXNow, fy = pbYNow, fvx = pbVxNow, fvy = pbVyNow;
                        final long fl = pbLockNow;
                        runOnUiThread(() -> {
                            if (session != this || fl != aiPreview.lockToken()) return;
                            float rx = fvx, ry = fvy;
                            if (rx < 0f || ry < 0f) {
                                RectF rect = computeDisplayedImageRect(binding.imgLiveView);
                                cachedImageRect = rect;
                                if (rect != null) {
                                    rx = rect.left + fx * rect.width();
                                    ry = rect.top + fy * rect.height();
                                }
                            }
                            if (rx >= 0f && ry >= 0f) binding.focusReticle.showFocusPoint(rx, ry, true);
                        });
                    }

                    if (slice != null && slice.header().isDup()) {
                        // No new H_MONI VSync yet (64 B header-only reply, 0 B DMA wasted).
                        latestTurboHeader = slice.header();
                        turboEmptyStreak = 0;
                        return 1;
                    }
                    if (slice == null || !slice.header().hasFrame()) {
                        turboEmptyStreak++;
                        if (turboEmptyStreak == 3 && turboMode == TurboBridgeProtocol.MODE_L0) {
                            turboMode = TurboBridgeProtocol.MODE_L1;
                        } else if (turboEmptyStreak >= 8) {
                            turboActive = false;
                            app.getDiagnosticLog().warn("liveview", "Turbo H_MONI 暂不可用，已回退原生 JPEG 取景");
                        }
                        return retry.emptyFrame();
                    }
                    turboEmptyStreak = 0;
                    lastReceivedNs = doneNs;
                    lastMoniSeq = slice.header().moniSeq();
                    rememberTurboHeader(lastReceivedNs, slice.header());
                    frames.publish(LiveFrames.Packet.ofTurbo(target, slice, start, lastReceivedNs));
                    target = null;
                    return 0;
                }
                var jpeg = app.getPtpTransport().fetchLiveViewFrame(target, timeoutMs);
                retry.success();
                if (jpeg == null) return retry.emptyFrame();
                lastReceivedNs = System.nanoTime();
                frames.publish(new LiveFrames.Packet(target,jpeg,start,lastReceivedNs));
                target = null;
                return 0;
            } catch (InterruptedException stop) {
                throw stop;
            } catch (Exception error) {
                if (turboActive && error instanceof com.mya1.transfer.ptp.PtpTransport.PtpResponseException pre
                        && pre.responseCode == 0x2005) {
                    turboActive = false;
                    return 0;
                }
                return retry.failure(error);
            } finally {
                if (target != null) frames.release(target);
            }
        }

        void holdWithPreview(int millis) throws InterruptedException {
            // Never dispatch a second control command until the S1 release in finally.
            LiveAfHold.run(millis, System::nanoTime, timeout -> {
                if (session != this || Thread.interrupted()) throw new InterruptedException();
                return readFrame(timeout);
            }, Thread::sleep);
        }

        void readLoop() {
            try { android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_URGENT_DISPLAY); }
            catch (SecurityException ignored) { }
            long lastHud = -1000, hudMax = 0;
            boolean justReceived = false;
            long reportStart = SystemClock.elapsedRealtime();
            final long[] turboWaitFrameNs = new long[1];
            try {
                probeTurbo();
                while (session == this && app.getPtpTransport().supportsLiveViewRemote()) {
                    syncTracking();
                    // AF commands always drain before HUD or next preview frame.
                    int remaining = commands.size();
                    while (session == this && remaining-- > 0) {
                        Runnable cmd = commands.poll();
                        if (cmd == null) break;
                        cmd.run();
                    }
                    if (session != this) break;
                    syncTracking();
                    long now = SystemClock.elapsedRealtime();
                    int afWaitMs = aiPreview.afPriorityWaitMs();
                    long hudIntervalMs = turboActive
                            ? (afWaitMs > 0 ? 5000L : 3000L)
                            : (afWaitMs > 0 ? 3000L : 1000L);
                    // Refresh periodic telemetry in the gap after a JPEG, never preempting AF.
                    if (commands.size() == 0 && (hudDirty || lastHud < 0 ||
                            (justReceived && now-lastHud >= hudIntervalMs))) {
                        long hudStart = System.nanoTime();
                        lastHud = now;
                        hudDirty = false;
                        try {
                            var hud = app.getPtpTransport().fetchCameraHud();
                            if (hud != null) {
                                var ap = hud.getFocusAreaProp();
                                if (ap != null) cachedFocusArea = ap.currentValue;
                                latestHud = hud;
                            }
                            runOnUiThread(() -> {
                                if (session != this) return;
                                renderHud(hud);
                            });
                        } catch (Exception ignored) { }
                        hudMax = Math.max(hudMax, System.nanoTime() - hudStart);
                        if (commands.size() > 0) continue;
                    }
                    if (session != this) break;
                    if (now - reportStart >= 10000) {
                        if (hudMax > 0 || retry.misses != 0 || retry.other != 0 || retry.empty != 0) {
                            app.getDiagnosticLog().info("liveview", String.format(Locale.US,
                                    "取帧 %d ms · 0x200F %d · 空帧 %d · 其他异常 %d · 计划等待 %d ms / HUD max %.2f ms",
                                    now - reportStart, retry.misses, retry.empty, retry.other, retry.waitMs, hudMax/1e6));
                        }
                        hudMax = 0;
                        retry.clearStats();
                        reportStart = now;
                    }
                    int delay = readFrame(tracking.held() ? 500 : 6000);
                    justReceived = delay == 0;
                    if (justReceived) {
                        if (turboActive) {
                            long token = aiPreview.lockToken();
                            int spotMs = pureSpotArea(cachedFocusArea) && token != 0
                                    ? (aiPreview.quickSpotReady() ? 6 : spotLatency.spotWindowMs()) : 0;
                            if (spotMs > 0) {
                                // A freshly published frame is often still decoding, with no
                                // inference in flight. Give D2DC priority before another USB read.
                                commands.awaitAfWindow(lastReceivedNs, spotMs);
                            } else if (canPiggybackCpAf(cachedFocusArea, token)) {
                                int budget = turboFollow.windowMs(lastReceivedNs);
                                if (!pbPending && budget > 0) commands.awaitAfWindow(lastReceivedNs, budget);
                            } else if (commands.size() == 0) {
                                int tw = aiPreview.turboAfWaitMs(turboWaitFrameNs);
                                if (tw > 0) {
                                    commands.awaitAfWindowFromNow(turboWaitFrameNs[0], tw);
                                }
                            }
                        } else {
                            int waitMs = aiPreview.afPriorityWaitMs();
                            if (waitMs > 0) {
                                // Wait for AI on this frame to emit AF before blocking USB on the next JPEG!
                                commands.awaitAfWindow(lastReceivedNs, waitMs);
                            }
                        }
                    } else {
                        commands.awaitCommand(delay);
                    }
                }
            } catch (InterruptedException stop) {
                Thread.currentThread().interrupt();
            } finally {
                boolean interrupted=Thread.interrupted();
                if (turboActive) {
                    try {
                        app.getPtpTransport().sendTurboAfProposal(TurboBridgeProtocol.encodeClearProposal());
                    } catch (Exception ignored) { }
                }
                for (int i=0; i<2 && tracking.held(); i++) {
                    try { tracking.sync(0); }
                    catch (Exception err) {
                        app.getDiagnosticLog().warn("remote","退出时释放 S1 失败："+err.getMessage());
                    }
                }
                if (interrupted) Thread.currentThread().interrupt();
                frames.close();
            }
        }

        void decodeLoop() {
            BitmapFactory.Options opts = new BitmapFactory.Options();
            opts.inScaled = false;
            opts.inPreferredConfig = Bitmap.Config.ARGB_8888;
            boolean canSample = false;
            LiveFrames.Packet previous = null;
            try { android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_DISPLAY); }
            catch (SecurityException ignored) { }
            try (var hint = new DecodeHint(getApplicationContext());
                 var decoder = new LiveJpeg(message -> app.getDiagnosticLog().info("liveview",message))) {
                while (session == this) {
                    LiveFrames.Packet packet = frames.take();
                    if (packet == null) return;
                    int sample = canSample && !zoomed2x && aiPreview.halfPreview() ? 2 : 1;
                    if (sample == opts.inSampleSize && packet.repeats(previous)) {
                        frames.release(packet.owner());
                        commands.signalAiDone(packet.received());
                        duplicates++;
                        continue;
                    }
                    if (previous != null) frames.release(previous.owner());
                    previous = null;
                    long start = System.nanoTime();
                    Bitmap bitmap;
                    if (packet.isTurbo()) {
                        var slice = packet.turbo();
                        var hdr = slice.header();
                        Bitmap dst = pool.take(hdr.width(), hdr.height());
                        if (dst == null) {
                            dst = Bitmap.createBitmap(hdr.width(), hdr.height(), Bitmap.Config.ARGB_8888);
                        } else {
                            reused++;
                        }
                        boolean ok = TurboYuv.uyvyToBitmap(
                                slice.data(), slice.pixelOffset(), slice.pixelLength(),
                                hdr.width(), hdr.height(), hdr.stridePixels(), dst);
                        bitmap = ok ? dst : null;
                    } else {
                        var jpeg = packet.jpeg();
                        opts.inMutable = true;
                        opts.inBitmap = sample==opts.inSampleSize ? pool.take(decodedWidth,decodedHeight) : null;
                        opts.inSampleSize = sample;
                        try {
                            bitmap = decoder.decode(jpeg,opts);
                            if (bitmap!=null && bitmap==opts.inBitmap) reused++;
                        } catch (IllegalArgumentException mismatch) {
                            if (opts.inBitmap==null) throw mismatch;
                            opts.inBitmap = null;
                            bitmap = decoder.decode(jpeg,opts);
                        } finally {
                            opts.inBitmap = null;
                        }
                    }
                    if (bitmap == null || session != this) {
                        frames.release(packet.owner());
                        continue;
                    }
                    previous = packet;
                    long end = System.nanoTime();
                    hint.report(end-start);
                    OpticalClock clock = optical;
                    if (clock != null) clock.sample(bitmap, packet.requested(), packet.received(), end);
                    LiveImage next = new LiveImage(pool,bitmap,packet.received());
                    aiPreview.offer(next,packet.received());
                    LiveImage dropped = latest.getAndSet(next);
                    if (dropped==null) postDisplay();
                    else dropped.release();
                    if (!packet.isTurbo() && sample==1) canSample = Math.max(bitmap.getWidth(),bitmap.getHeight())>=1024;
                    if (bitmap.getWidth()!=decodedWidth || bitmap.getHeight()!=decodedHeight) {
                        decodedWidth = bitmap.getWidth();
                        decodedHeight = bitmap.getHeight();
                        String res = packet.isTurbo()
                                ? "TURBO " + bitmap.getWidth() + "×" + bitmap.getHeight()
                                    + (bitmap.getWidth() <= 360 ? " · 极速" : " · 高清")
                                : bitmap.getWidth()+"×"+bitmap.getHeight()+(sample==2 ? " · 中心 AI" : "");
                        app.getDiagnosticLog().info("liveview","实时取景 "+res+" ("+packet.payloadBytes()+" B)");
                        runOnUiThread(() -> { if (session == this) binding.txtLiveRes.setText(res); });
                    }
                    usbNanos += packet.received()-packet.requested();
                    waitNanos += start-packet.received();
                    decodeNanos += end-start;
                    jpegTimes[measured] = end-start;
                    jpegBytes += packet.payloadBytes();
                    long received = packet.received();
                    if (lastImageNs != 0) maxGapNs = Math.max(maxGapNs,received-lastImageNs);
                    if (windowStartNs == 0) windowStartNs = received;
                    lastImageNs = received;
                    int reportEvery = packet.isTurbo() ? 60 : jpegTimes.length;
                    if (++measured == reportEvery) {
                        java.util.Arrays.sort(jpegTimes, 0, reportEvery);
                        double fps = (measured-1)*1e9 / Math.max(1L,received-windowStartNs);
                        if (packet.isTurbo()) {
                            var h = packet.turbo().header();
                            android.util.Log.i("MyA1-Turbo", String.format(Locale.US,
                                    "60帧 · %.1f fps · USB %.2f ms · NEON %.2f ms · camDMA %d us (zc=%d buf=%dKB urb=%dKB) · seq=%d · inj=(r2:%d hu:%d rt:%d h10:%d)",
                                    fps, usbNanos / (reportEvery * 1e6), decodeNanos / (reportEvery * 1e6),
                                    h.camLastDmaUs(), h.zeroCopyDma() ? 1 : 0, h.camBufCapKb(),
                                    app.getPtpTransport().getMaxSingleUrbKb(),
                                    h.moniSeq(), h.afR2Inj(), h.afHuInj(), h.rtAfInj(), h.isH10Armed() ? 1 : 0));
                        } else {
                            app.getDiagnosticLog().info("liveview", String.format(Locale.US,
                                    "300 帧平均 · PTP %.2f ms · 等待解码 %.2f ms · JPEG %.2f ms · %.1f KiB · JPEG P50/P95 %.2f/%.2f ms · 解码输入 %.1f fps · 最大收帧间隔 %.2f ms · 累计替换 %d 帧 · 跳过重复 %d 帧 · 复用 %d",
                                    usbNanos/300e6,waitNanos/300e6,decodeNanos/300e6,jpegBytes/(300.0*1024),
                                    jpegTimes[149]/1e6,jpegTimes[284]/1e6,fps,maxGapNs/1e6,frames.replaced(),duplicates,reused));
                        }
                        windowStartNs = maxGapNs = jpegBytes = 0;
                        usbNanos = waitNanos = decodeNanos = measured = reused = 0;
                    }
                }
            } catch (InterruptedException stop) {
                Thread.currentThread().interrupt();
            } finally {
                if (previous != null) frames.release(previous.owner());
            }
        }

        void postDisplay() {
            binding.imgLiveView.postOnAnimation(() -> {
                if (session != this) return;
                LiveImage next = latest.getAndSet(null);
                if (next == null) return;
                LiveImage previous = displayed;
                binding.imgLiveView.setImageBitmap(next.image);
                cachedImageRect = computeDisplayedImageRect(binding.imgLiveView);
                displayed = next;
                // Only return the previous image once its replacement has been submitted.
                // On unsupported surfaces leave reclamation to the framework.
                if (previous!=null && android.os.Build.VERSION.SDK_INT>=29
                        && binding.imgLiveView.isHardwareAccelerated()) {
                    binding.imgLiveView.getViewTreeObserver().registerFrameCommitCallback(previous::release);
                }
                shown++;
                long now = SystemClock.elapsedRealtime();
                if (now-fpsStart >= 1000) {
                    binding.txtLiveFps.setText("LIVE · "+Math.round(shown*1000.0/(now-fpsStart))+" fps");
                    fpsStart = now;
                    shown = 0;
                }
            });
        }
    }

    private void renderHud(SonyRemoteControl.CameraHud hud) {
        if (hud == null) return;
        var area = hud.getFocusAreaProp();
        if (area != null && !allowAiTrack(session, area.currentValue)) aiPreview.unlock();
        binding.btnHudShutter.setText(hud.shutterText());
        binding.btnHudAperture.setText(hud.apertureText());
        binding.btnHudIso.setText(hud.isoText());
        binding.btnHudEv.setText(hud.evText());
        binding.txtRemoteFocusMode.setText(hud.focusModeText());
        binding.txtRemoteFocusArea.setText(hud.focusAreaText());
        String bat = hud.batteryText();
        binding.txtRemoteBattery.setText(bat.isEmpty() ? "" : "🔋 " + bat);
        boolean rec = hud.isRecording();
        binding.txtRemoteRecBadge.setVisibility(rec ? View.VISIBLE : View.GONE);
        binding.btnRemoteRec.setText(rec ? "■停止" : "●REC");
    }

    private void togglePropPicker(int propCode) {
        if (activePickerPropCode == propCode && binding.remotePickerScroll.getVisibility() == View.VISIBLE) {
            binding.remotePickerScroll.setVisibility(View.GONE);
            activePickerPropCode = 0;
            return;
        }
        SonyRemoteControl.CameraHud hud = latestHud;
        SonyRemoteControl.ExtProp prop = hud != null ? hud.get(propCode) : null;
        if (prop == null || !prop.isAdjustable()) {
            Toast.makeText(this, "当前模式下该参数由机身锁定或不可调", Toast.LENGTH_SHORT).show();
            return;
        }
        activePickerPropCode = propCode;
        binding.remotePickerChipGroup.removeAllViews();
        View selectedChip = null;
        for (long val : prop.enumValues) {
            Chip chip = new Chip(this);
            chip.setCheckable(true);
            chip.setText(SonyRemoteControl.formatPropValue(propCode, val));
            boolean isCurrent = (val == prop.currentValue);
            chip.setChecked(isCurrent);
            if (isCurrent) selectedChip = chip;
            chip.setOnClickListener(v -> {
                binding.remotePickerScroll.setVisibility(View.GONE);
                activePickerPropCode = 0;
                enqueue(() -> {
                    try {
                        app.getPtpTransport().setCameraExtProp(propCode, prop.dataType, val);
                        hudDirty = true;
                    } catch (Exception err) {
                        runOnUiThread(() -> Toast.makeText(
                                this, "参数写入失败：" + err.getMessage(), Toast.LENGTH_SHORT).show());
                    }
                });
            });
            binding.remotePickerChipGroup.addView(chip);
        }
        binding.remotePickerScroll.setVisibility(View.VISIBLE);
        if (selectedChip != null) {
            View target = selectedChip;
            binding.remotePickerScroll.post(() ->
                    binding.remotePickerScroll.smoothScrollTo(Math.max(0, target.getLeft() - 160), 0));
        }
    }
}
