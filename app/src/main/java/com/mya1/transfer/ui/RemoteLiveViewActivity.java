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
    public static final String EXTRA_CAPTURED_ANY = "captured_any";

    private ActivityRemoteLiveViewBinding binding;
    private MyA1Application app;

    private volatile LiveSession session;
    private volatile boolean hudDirty;
    private volatile SonyRemoteControl.CameraHud latestHud;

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
        aiPreview = new AiPreview(binding);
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
            if (event.getAction() == MotionEvent.ACTION_UP) {
                handleViewfinderTap(event.getX(), event.getY());
            }
            return true;
        });

        binding.btnRemoteAf.setOnClickListener(v -> enqueue(() -> {
            try {
                app.getPtpTransport().triggerAutofocusPulse();
            } catch (Exception err) {
                runOnUiThread(() -> Toast.makeText(this, "对焦失败：" + err.getMessage(), Toast.LENGTH_SHORT).show());
            }
        }));

        binding.btnRemoteShutter.setOnClickListener(v -> {
            binding.shutterFlashOverlay.setAlpha(0.75f);
            binding.shutterFlashOverlay.animate().alpha(0f).setDuration(200).start();
            enqueue(() -> {
                try {
                    app.getPtpTransport().triggerShutterCapture();
                    capturedAny = true;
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
        binding.btnZoneCancel.setOnClickListener(v -> sendFocus(true,0,0,0,0,0));
    }

    private void enqueue(Runnable command) {
        LiveSession live = session;
        if (live != null) live.commands.add(command);
    }

    @Override
    protected void onResume() {
        super.onResume();
        hideSystemBars();
        startLiveViewLoop();
    }

    @Override
    protected void onPause() {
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
        if (imgRect == null || imgRect.width() <= 0 || imgRect.height() <= 0) return;

        float clampedX = Math.max(imgRect.left, Math.min(imgRect.right, touchX));
        float clampedY = Math.max(imgRect.top, Math.min(imgRect.bottom, touchY));
        float normX = (clampedX - imgRect.left) / imgRect.width();
        float normY = (clampedY - imgRect.top) / imgRect.height();

        binding.txtTouchHint.setVisibility(View.GONE);
        binding.focusReticle.showFocusPoint(clampedX, clampedY, false);

        SonyRemoteControl.CameraHud hud = latestHud;
        SonyRemoteControl.ExtProp areaProp = hud != null ? hud.getFocusAreaProp() : null;
        long activeArea = areaProp != null ? areaProp.currentValue : 0L;

        sendFocus(false,normX,normY,activeArea,clampedX,clampedY);
    }

    private void sendFocus(boolean cancel, float x, float y, long area, float viewX, float viewY) {
        LiveSession live = session;
        if (live == null) return;
        long queued = System.nanoTime();
        live.commands.focus(cancel,version -> {
            long start = System.nanoTime();
            try {
                if (cancel) app.getPtpTransport().cancelRemoteTouch();
                else app.getPtpTransport().setTouchFocusPoint(x,y,area);
                runOnUiThread(() -> {
                    if (session != live || !live.commands.current(version)) return;
                    if (cancel) binding.focusReticle.clearFocusPoint();
                    else binding.focusReticle.showFocusPoint(viewX,viewY,true);
                    binding.btnZoneCancel.setVisibility(cancel ? View.GONE : View.VISIBLE);
                });
            } catch (Exception err) {
                runOnUiThread(() -> {
                    if (session != live || !live.commands.current(version)) return;
                    if (!cancel) binding.focusReticle.clearFocusPoint();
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
        final LiveCommands commands = new LiveCommands();
        final LiveFrames frames = new LiveFrames();
        final Thread usb = new Thread(this::readLoop, "MyA1-PTP");
        final Thread decoder = new Thread(this::decodeLoop, "MyA1-JPEG");
        final AtomicReference<Bitmap> latest = new AtomicReference<>();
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
            latest.set(null);
        }

        void readLoop() {
            long lastHud = -1000;
            try {
                while (session == this && app.getPtpTransport().supportsLiveViewRemote()) {
                    // Commands arriving during a slow press must not starve the next frame.
                    int remaining = commands.size();
                    while (session == this && remaining-- > 0) {
                        Runnable cmd = commands.poll();
                        if (cmd == null) break;
                        cmd.run();
                    }
                    if (session != this) break;
                    long now = SystemClock.elapsedRealtime();
                    if (hudDirty || now-lastHud >= 1000) {
                        lastHud = now;
                        hudDirty = false;
                        try {
                            var hud = app.getPtpTransport().fetchCameraHud();
                            runOnUiThread(() -> {
                                if (session != this) return;
                                latestHud = hud;
                                renderHud(hud);
                            });
                        } catch (Exception ignored) { }
                    }
                    if (session != this) break;
                    LiveViewBuffer target = frames.acquire();
                    try {
                        long start = System.nanoTime();
                        var jpeg = app.getPtpTransport().fetchLiveViewFrame(target);
                        if (jpeg != null) {
                            frames.publish(new LiveFrames.Packet(target,jpeg,start,System.nanoTime()));
                            target = null; // ownership transferred to decoder
                        } else Thread.sleep(30);
                    } catch (InterruptedException stop) {
                        break;
                    } catch (Exception error) {
                        if (session == this) Thread.sleep(120);
                    } finally {
                        if (target != null) frames.release(target);
                    }
                }
            } catch (InterruptedException stop) {
                Thread.currentThread().interrupt();
            } finally {
                frames.close();
            }
        }

        void decodeLoop() {
            BitmapFactory.Options opts = new BitmapFactory.Options();
            opts.inScaled = false;
            opts.inPreferredConfig = Bitmap.Config.ARGB_8888;
            boolean canSample = false;
            LiveFrames.Packet previous = null;
            try (var decoder = new LiveJpeg(message -> app.getDiagnosticLog().info("liveview",message))) {
                while (session == this) {
                    LiveFrames.Packet packet = frames.take();
                    if (packet == null) return;
                    int sample = canSample && !zoomed2x && aiPreview.halfPreview() ? 2 : 1;
                    if (sample == opts.inSampleSize && packet.repeats(previous)) {
                        frames.release(packet.owner());
                        duplicates++;
                        continue;
                    }
                    if (previous != null) frames.release(previous.owner());
                    previous = null;
                    var jpeg = packet.jpeg();
                    long start = System.nanoTime();
                    opts.inSampleSize = sample;
                    Bitmap bitmap = decoder.decode(jpeg,opts);
                    if (bitmap == null || session != this) {
                        frames.release(packet.owner());
                        continue;
                    }
                    previous = packet;
                    long end = System.nanoTime();
                    aiPreview.offer(bitmap,packet.received());
                    if (latest.getAndSet(bitmap) == null) postDisplay();
                    if (sample==1) canSample = Math.max(bitmap.getWidth(),bitmap.getHeight())>=1024;
                    if (bitmap.getWidth()!=decodedWidth || bitmap.getHeight()!=decodedHeight) {
                        decodedWidth = bitmap.getWidth();
                        decodedHeight = bitmap.getHeight();
                        String res = bitmap.getWidth()+"×"+bitmap.getHeight()+(sample==2 ? " · 中心 AI" : "");
                        app.getDiagnosticLog().info("liveview","实时取景 "+res+" ("+jpeg.length()+" B)");
                        runOnUiThread(() -> { if (session == this) binding.txtLiveRes.setText(res); });
                    }
                    usbNanos += packet.received()-packet.requested();
                    waitNanos += start-packet.received();
                    decodeNanos += end-start;
                    jpegTimes[measured] = end-start;
                    jpegBytes += jpeg.length();
                    long received = packet.received();
                    if (lastImageNs != 0) maxGapNs = Math.max(maxGapNs,received-lastImageNs);
                    if (windowStartNs == 0) windowStartNs = received;
                    lastImageNs = received;
                    if (++measured == jpegTimes.length) {
                        java.util.Arrays.sort(jpegTimes);
                        double fps = (measured-1)*1e9 / Math.max(1L,received-windowStartNs);
                        app.getDiagnosticLog().info("liveview", String.format(Locale.US,
                                "300 帧平均 · PTP %.2f ms · 等待解码 %.2f ms · JPEG %.2f ms · %.1f KiB · JPEG P50/P95 %.2f/%.2f ms · 解码输入 %.1f fps · 最大收帧间隔 %.2f ms · 累计替换 %d 帧 · 跳过重复 %d 帧",
                                usbNanos/300e6,waitNanos/300e6,decodeNanos/300e6,jpegBytes/(300.0*1024),
                                jpegTimes[149]/1e6,jpegTimes[284]/1e6,fps,maxGapNs/1e6,frames.replaced(),duplicates));
                        windowStartNs = maxGapNs = jpegBytes = 0;
                        usbNanos = waitNanos = decodeNanos = measured = 0;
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
                Bitmap bitmap = latest.getAndSet(null);
                if (bitmap == null) return;
                binding.imgLiveView.setImageBitmap(bitmap);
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
