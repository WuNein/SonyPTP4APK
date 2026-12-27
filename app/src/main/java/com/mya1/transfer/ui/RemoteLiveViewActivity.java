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
import java.util.concurrent.ConcurrentLinkedQueue;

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

    private volatile boolean liveViewActive = false;
    private Thread liveViewThread;
    private final ConcurrentLinkedQueue<Runnable> remoteCommands = new ConcurrentLinkedQueue<>();
    private volatile SonyRemoteControl.CameraHud latestHud;

    private int activePickerPropCode = 0;
    private boolean zoomed2x = false;
    private boolean portraitMode = false;
    private boolean capturedAny = false;
    private boolean loggedResolution = false;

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

        binding.btnRemoteAf.setOnClickListener(v -> remoteCommands.add(() -> {
            try {
                app.getPtpTransport().triggerAutofocusPulse();
            } catch (Exception err) {
                runOnUiThread(() -> Toast.makeText(this, "对焦失败：" + err.getMessage(), Toast.LENGTH_SHORT).show());
            }
        }));

        binding.btnRemoteShutter.setOnClickListener(v -> {
            binding.shutterFlashOverlay.setAlpha(0.75f);
            binding.shutterFlashOverlay.animate().alpha(0f).setDuration(200).start();
            remoteCommands.add(() -> {
                try {
                    app.getPtpTransport().triggerShutterCapture();
                    capturedAny = true;
                } catch (Exception err) {
                    runOnUiThread(() -> Toast.makeText(this, "拍摄失败：" + err.getMessage(), Toast.LENGTH_SHORT).show());
                }
            });
        });

        binding.btnRemoteRec.setOnClickListener(v -> remoteCommands.add(() -> {
            try {
                app.getPtpTransport().toggleMovieRecording();
            } catch (Exception err) {
                runOnUiThread(() -> Toast.makeText(this, "录像切换失败：" + err.getMessage(), Toast.LENGTH_SHORT).show());
            }
        }));

        // 1-tap RemoteTouch Cancel / AF Re-Center (0xD2E5)
        binding.btnZoneCancel.setOnClickListener(v -> remoteCommands.add(() -> {
            try {
                app.getPtpTransport().cancelRemoteTouch();
                runOnUiThread(() -> {
                    binding.focusReticle.clearFocusPoint();
                    binding.btnZoneCancel.setVisibility(View.GONE);
                });
            } catch (Exception err) {
                runOnUiThread(() -> Toast.makeText(this, "回中失败：" + err.getMessage(), Toast.LENGTH_SHORT).show());
            }
        }));
    }

    @Override
    protected void onResume() {
        super.onResume();
        hideSystemBars();
        startLiveViewLoop();
    }

    @Override
    protected void onPause() {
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

        remoteCommands.add(() -> {
            try {
                app.getPtpTransport().setTouchFocusPoint(normX, normY, activeArea);
                runOnUiThread(() -> {
                    binding.focusReticle.showFocusPoint(clampedX, clampedY, true);
                    binding.btnZoneCancel.setVisibility(View.VISIBLE);
                });
            } catch (Exception err) {
                runOnUiThread(() -> {
                    binding.focusReticle.clearFocusPoint();
                    Toast.makeText(this, err.getMessage(), Toast.LENGTH_SHORT).show();
                });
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
        if (liveViewActive || !app.getPtpTransport().supportsLiveViewRemote()) return;
        liveViewActive = true;
        app.getThumbnailLoader().setPaused(true);
        liveViewThread = new Thread(this::liveViewLoop, "MyA1-LiveViewLandscape");
        liveViewThread.setDaemon(true);
        liveViewThread.start();
    }

    private void stopLiveViewLoop() {
        liveViewActive = false;
        remoteCommands.clear();
        Thread t = liveViewThread;
        liveViewThread = null;
        if (t != null) t.interrupt();
        app.getThumbnailLoader().setPaused(false);
    }

    private void liveViewLoop() {
        long lastHudMs = 0L;
        long fpsWindowStart = System.currentTimeMillis();
        int fpsFrames = 0;

        BitmapFactory.Options decodeOpts = new BitmapFactory.Options();
        decodeOpts.inScaled = false;
        decodeOpts.inPreferredConfig = Bitmap.Config.ARGB_8888;

        while (liveViewActive && app.getPtpTransport().supportsLiveViewRemote()) {
            boolean ranCommand = false;
            Runnable cmd;
            while ((cmd = remoteCommands.poll()) != null) {
                cmd.run();
                ranCommand = true;
            }

            long now = System.currentTimeMillis();
            if (ranCommand || now - lastHudMs >= 1000L) {
                lastHudMs = now;
                try {
                    SonyRemoteControl.CameraHud hud = app.getPtpTransport().fetchCameraHud();
                    latestHud = hud;
                    runOnUiThread(() -> renderHud(hud));
                } catch (Exception ignored) {
                }
            }

            if (!liveViewActive) break;

            try {
                byte[] jpeg = app.getPtpTransport().fetchLiveViewFrame();
                if (jpeg != null && jpeg.length > 0 && liveViewActive) {
                    Bitmap frame = BitmapFactory.decodeByteArray(jpeg, 0, jpeg.length, decodeOpts);
                    if (frame != null && liveViewActive) {
                        if (!loggedResolution) {
                            loggedResolution = true;
                            int fw = frame.getWidth();
                            int fh = frame.getHeight();
                            app.getDiagnosticLog().info("liveview",
                                    "实时取景原生分辨率：" + fw + "×" + fh + " (" + jpeg.length + " B)");
                            runOnUiThread(() -> binding.txtLiveRes.setText(fw + "×" + fh));
                        }
                        fpsFrames++;
                        long dt = System.currentTimeMillis() - fpsWindowStart;
                        String fpsText = null;
                        if (dt >= 1000L) {
                            int fps = (int) Math.round(fpsFrames * 1000.0 / dt);
                            fpsText = "LIVE · " + fps + " fps";
                            fpsFrames = 0;
                            fpsWindowStart = System.currentTimeMillis();
                        }
                        String finalFps = fpsText;
                        runOnUiThread(() -> {
                            if (!liveViewActive) return;
                            binding.imgLiveView.setImageBitmap(frame);
                            if (finalFps != null) binding.txtLiveFps.setText(finalFps);
                        });
                    }
                } else {
                    Thread.sleep(30);
                }
            } catch (InterruptedException ie) {
                break;
            } catch (Exception err) {
                try {
                    Thread.sleep(120);
                } catch (InterruptedException ie) {
                    break;
                }
            }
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
                remoteCommands.add(() -> {
                    try {
                        app.getPtpTransport().setCameraExtProp(propCode, prop.dataType, val);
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
