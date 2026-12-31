package com.mya1.transfer.ui;

import android.Manifest;
import android.app.PendingIntent;
import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.content.pm.PackageManager;
import android.content.res.Configuration;
import android.hardware.usb.UsbDevice;
import android.hardware.usb.UsbManager;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.view.LayoutInflater;
import android.view.MenuItem;
import android.view.View;
import android.view.WindowManager;
import android.widget.TextView;
import android.widget.Toast;

import androidx.activity.result.ActivityResultLauncher;
import androidx.activity.result.contract.ActivityResultContracts;
import androidx.annotation.Nullable;
import androidx.appcompat.app.AlertDialog;
import androidx.appcompat.app.AppCompatActivity;
import androidx.core.content.ContextCompat;
import androidx.core.view.WindowCompat;
import androidx.core.view.WindowInsetsCompat;
import androidx.core.view.WindowInsetsControllerCompat;
import androidx.recyclerview.widget.GridLayoutManager;

import com.google.android.material.chip.Chip;
import com.google.android.material.dialog.MaterialAlertDialogBuilder;
import com.google.android.material.navigation.NavigationBarView;
import com.google.android.material.progressindicator.LinearProgressIndicator;
import com.google.android.material.snackbar.Snackbar;
import com.mya1.transfer.MyA1Application;
import com.mya1.transfer.R;
import com.mya1.transfer.databinding.ActivityMainBinding;
import com.mya1.transfer.export.ImportedGalleryRepository;
import com.mya1.transfer.ptp.CameraItem;
import com.mya1.transfer.export.MediaStoreExporter;
import com.mya1.transfer.ptp.PtpTransport;
import com.mya1.transfer.ptp.SonyCameraProfiles;
import com.mya1.transfer.ptp.SonyRemoteControl;
import com.mya1.transfer.ptp.LiveViewBuffer;

import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import java.util.concurrent.ConcurrentLinkedQueue;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.UUID;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Main Material Design 3 activity for MyA1.
 * Zero login, zero cloud bloat — pure USB MTP Sony A1 10-bit HEIF & RAW transfer.
 */
public final class MainActivity extends AppCompatActivity {
    private static final String USB_PERMISSION_ACTION = "com.mya1.transfer.USB_PERMISSION";

    private ActivityMainBinding binding;
    private MyA1Application app;

    private CameraGridAdapter cameraAdapter;
    private ImportedGridAdapter importedAdapter;

    private final ExecutorService usbExecutor = Executors.newSingleThreadExecutor();
    private final ExecutorService localExecutor = Executors.newSingleThreadExecutor();

    private CameraItem.MediaKind activeFilter = null;
    private boolean groupRawHeifPairs = true;
    private boolean usbBusy = false;
    private boolean activityResumed = false;
    private final Handler usbAutoWatchHandler = new Handler(Looper.getMainLooper());
    private final Runnable usbAutoWatchTask = new Runnable() {
        @Override
        public void run() {
            if (!activityResumed) return;
            if (!app.getPtpTransport().isConnected() && !usbBusy) {
                if (app.getPtpTransport().hasReadyCameraDevice()) {
                    connectAndScanCamera();
                    return;
                } else if (app.getPtpTransport().isWaitingForSonyModeSelect()) {
                    binding.topAppBar.setSubtitle("请在 A1 上选择「遥控拍摄」或「图像传输」");
                    connectAndScanCamera();
                    return;
                }
            }
            usbAutoWatchHandler.postDelayed(this, 1200L);
        }
    };

    // Live View & Sony PC Remote control state
    private volatile boolean liveViewActive = false;
    private Thread liveViewThread;
    private final ConcurrentLinkedQueue<Runnable> remoteCommands = new ConcurrentLinkedQueue<>();
    private volatile SonyRemoteControl.CameraHud latestHud;
    private int activePickerPropCode = 0;

    private final Runnable onPhysicalUsbDetached = () -> {
        stopLiveView();
        usbBusy = false;
        resetUiToDisconnected(false);
    };

    private final BroadcastReceiver usbDetachReceiver = new BroadcastReceiver() {
        @Override
        public void onReceive(Context context, Intent intent) {
            String action = intent.getAction();
            UsbDevice device = Build.VERSION.SDK_INT >= 33
                    ? intent.getParcelableExtra(UsbManager.EXTRA_DEVICE, UsbDevice.class)
                    : intent.getParcelableExtra(UsbManager.EXTRA_DEVICE);
            if (UsbManager.ACTION_USB_DEVICE_DETACHED.equals(action)) {
                if (!app.getPtpTransport().matchesConnectedDevice(device)) return;
                app.getThumbnailLoader().clearPendingQueue();
                app.getPtpTransport().forceDisconnect("检测到 USB 物理断开，已主动释放软件连接");
                app.setCurrentSnapshot(null);
                onPhysicalUsbDetached.run();
            } else if (UsbManager.ACTION_USB_DEVICE_ATTACHED.equals(action)) {
                if (!app.getPtpTransport().isConnected() && !usbBusy) {
                    connectAndScanCamera();
                }
            }
        }
    };

    private final ActivityResultLauncher<Intent> remoteLiveViewLauncher =
            registerForActivityResult(new ActivityResultContracts.StartActivityForResult(), result -> {
                navBar().setSelectedItemId(R.id.nav_camera);
                if (result.getData() != null
                        && result.getData().getBooleanExtra(RemoteLiveViewActivity.EXTRA_CAPTURED_ANY, false)
                        && app.getPtpTransport().isConnected()) {
                    rescanConnectedCamera();
                }
            });

    private final ActivityResultLauncher<String> mediaPermissionLauncher =
            registerForActivityResult(new ActivityResultContracts.RequestPermission(), granted -> {
                refreshImportedGallery();
            });

    @Override
    protected void onCreate(@Nullable Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        applyLandscapeImmersiveIfNeeded();
        binding = ActivityMainBinding.inflate(getLayoutInflater());
        setContentView(binding.getRoot());
        app = (MyA1Application) getApplication();

        setupToolbar();
        setupBottomNav();
        setupCameraTab();
        setupRemoteTab();
        setupImportedTab();
        registerUsbReceiver();
        app.addUsbDetachListener(onPhysicalUsbDetached);

        if (app.getPtpTransport().isConnected() && app.getCurrentSnapshot() != null) {
            renderSnapshot(app.getCurrentSnapshot());
        } else if (UsbManager.ACTION_USB_DEVICE_ATTACHED.equals(getIntent().getAction())) {
            connectAndScanCamera();
        }
    }

    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        setIntent(intent);
        if (UsbManager.ACTION_USB_DEVICE_ATTACHED.equals(intent.getAction())
                && !app.getPtpTransport().isConnected()
                && !usbBusy) {
            connectAndScanCamera();
        }
    }

    @Override
    protected void onResume() {
        super.onResume();
        activityResumed = true;
        applyLandscapeImmersiveIfNeeded();
        if (cameraAdapter != null) {
            cameraAdapter.notifyDataSetChanged(); // Refresh exported check badges after returning from viewer
        }
        if (binding.importedPage.getVisibility() == View.VISIBLE) {
            refreshImportedGallery();
        } else if (binding.remotePage.getVisibility() == View.VISIBLE) {
            startLiveViewIfReady();
        }
        scheduleUsbAutoWatch(400L);
    }

    @Override
    protected void onPause() {
        activityResumed = false;
        usbAutoWatchHandler.removeCallbacks(usbAutoWatchTask);
        stopLiveView();
        super.onPause();
    }

    private void scheduleUsbAutoWatch(long delayMs) {
        usbAutoWatchHandler.removeCallbacks(usbAutoWatchTask);
        if (activityResumed && !app.getPtpTransport().isConnected()) {
            usbAutoWatchHandler.postDelayed(usbAutoWatchTask, delayMs);
        }
    }

    @Override
    protected void onDestroy() {
        stopLiveView();
        app.removeUsbDetachListener(onPhysicalUsbDetached);
        try {
            unregisterReceiver(usbDetachReceiver);
        } catch (IllegalArgumentException ignored) {
        }
        usbExecutor.shutdownNow();
        localExecutor.shutdownNow();
        super.onDestroy();
    }

    private void applyLandscapeImmersiveIfNeeded() {
        boolean isLandscape = getResources().getConfiguration().orientation == Configuration.ORIENTATION_LANDSCAPE;
        WindowCompat.setDecorFitsSystemWindows(getWindow(), !isLandscape);
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            WindowManager.LayoutParams lp = getWindow().getAttributes();
            lp.layoutInDisplayCutoutMode = isLandscape
                    ? (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R
                        ? WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_ALWAYS
                        : WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES)
                    : WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_DEFAULT;
            getWindow().setAttributes(lp);
        }
        WindowInsetsControllerCompat controller =
                WindowCompat.getInsetsController(getWindow(), getWindow().getDecorView());
        if (controller != null) {
            if (isLandscape) {
                controller.setSystemBarsBehavior(
                        WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE);
                controller.hide(WindowInsetsCompat.Type.systemBars());
            } else {
                controller.show(WindowInsetsCompat.Type.systemBars());
            }
        }
    }

    private void registerUsbReceiver() {
        IntentFilter filter = new IntentFilter();
        filter.addAction(UsbManager.ACTION_USB_DEVICE_DETACHED);
        filter.addAction(UsbManager.ACTION_USB_DEVICE_ATTACHED);
        if (Build.VERSION.SDK_INT >= 33) {
            registerReceiver(usbDetachReceiver, filter, Context.RECEIVER_NOT_EXPORTED);
        } else {
            registerReceiver(usbDetachReceiver, filter);
        }
    }

    private void setupToolbar() {
        binding.topAppBar.setOnMenuItemClickListener(this::onToolbarMenuClicked);
        AiPreview.addVideoTest(this, binding.btnConnectCamera);
        if (binding.btnLandSelect != null) {
            binding.btnLandSelect.setOnClickListener(v -> toggleSelectionMode());
        }
        if (binding.btnLandRefresh != null) {
            binding.btnLandRefresh.setOnClickListener(v -> triggerRefreshAction());
        }
        if (binding.btnLandDiag != null) {
            binding.btnLandDiag.setOnClickListener(v ->
                    new DiagnosticsBottomSheet().show(getSupportFragmentManager(), "diagnostics"));
        }
        if (binding.btnLandDisconnect != null) {
            binding.btnLandDisconnect.setOnClickListener(v -> disconnectCamera(true));
        }
    }

    private void toggleSelectionMode() {
        if (!app.getPtpTransport().isConnected()) {
            Snackbar.make(binding.rootCoordinator, "请先连接相机", Snackbar.LENGTH_SHORT).show();
            return;
        }
        cameraAdapter.setSelectionMode(!cameraAdapter.isSelectionMode());
    }

    private void triggerRefreshAction() {
        if (binding.importedPage.getVisibility() == View.VISIBLE) {
            refreshImportedGallery();
        } else if (app.getPtpTransport().isConnected()) {
            rescanConnectedCamera();
        } else {
            connectAndScanCamera();
        }
    }

    private boolean onToolbarMenuClicked(MenuItem item) {
        int id = item.getItemId();
        if (id == R.id.action_select_mode) {
            toggleSelectionMode();
            return true;
        } else if (id == R.id.action_refresh) {
            triggerRefreshAction();
            return true;
        } else if (id == R.id.action_diagnostics) {
            new DiagnosticsBottomSheet().show(getSupportFragmentManager(), "diagnostics");
            return true;
        } else if (id == R.id.action_disconnect) {
            disconnectCamera(true);
            return true;
        }
        return false;
    }

    private NavigationBarView navBar() {
        return (NavigationBarView) binding.bottomNav;
    }

    private void setupBottomNav() {
        navBar().setOnItemSelectedListener(item -> {
            int id = item.getItemId();
            if (id == R.id.nav_camera) {
                stopLiveView();
                binding.cameraPage.setVisibility(View.VISIBLE);
                binding.remotePage.setVisibility(View.GONE);
                binding.importedPage.setVisibility(View.GONE);
                updateExportFabVisibility();
                return true;
            } else if (id == R.id.nav_remote) {
                if (app.getPtpTransport().supportsLiveViewRemote()) {
                    stopLiveView();
                    remoteLiveViewLauncher.launch(new Intent(this, RemoteLiveViewActivity.class));
                    return false;
                }
                binding.cameraPage.setVisibility(View.GONE);
                binding.remotePage.setVisibility(View.VISIBLE);
                binding.importedPage.setVisibility(View.GONE);
                binding.exportFab.setVisibility(View.GONE);
                startLiveViewIfReady();
                return true;
            } else if (id == R.id.nav_imported) {
                stopLiveView();
                binding.cameraPage.setVisibility(View.GONE);
                binding.remotePage.setVisibility(View.GONE);
                binding.importedPage.setVisibility(View.VISIBLE);
                binding.exportFab.setVisibility(View.GONE);
                ensureReadMediaPermissionThenLoad();
                return true;
            }
            return false;
        });
    }

    private void setupRemoteTab() {
        binding.btnRemoteConnect.setOnClickListener(v -> {
            navBar().setSelectedItemId(R.id.nav_camera);
            connectAndScanCamera();
        });
        binding.btnHudShutter.setOnClickListener(v -> togglePropPicker(SonyRemoteControl.PROP_SHUTTER_SPEED));
        binding.btnHudAperture.setOnClickListener(v -> togglePropPicker(SonyRemoteControl.PROP_F_NUMBER));
        binding.btnHudIso.setOnClickListener(v -> togglePropPicker(SonyRemoteControl.PROP_ISO));
        binding.btnHudEv.setOnClickListener(v -> togglePropPicker(SonyRemoteControl.PROP_EXPOSURE_BIAS));
        binding.txtRemoteFocusMode.setOnClickListener(v -> togglePropPicker(SonyRemoteControl.PROP_FOCUS_MODE));

        binding.btnRemoteAf.setOnClickListener(v -> remoteCommands.add(() -> {
            try {
                app.getPtpTransport().triggerAutofocusPulse();
            } catch (Exception err) {
                runOnUiThread(() -> Toast.makeText(this, "对焦失败：" + err.getMessage(), Toast.LENGTH_SHORT).show());
            }
        }));

        binding.btnRemoteShutter.setOnClickListener(v -> {
            binding.shutterFlashOverlay.setAlpha(0.75f);
            binding.shutterFlashOverlay.animate().alpha(0f).setDuration(220).start();
            remoteCommands.add(() -> {
                try {
                    app.getPtpTransport().triggerShutterCapture();
                    runOnUiThread(() -> Snackbar.make(
                            binding.rootCoordinator,
                            "已触发快门拍摄（切回「相机卡」下拉刷新即可导入）",
                            Snackbar.LENGTH_SHORT).show());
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
    }

    private void startLiveViewIfReady() {
        if (!app.getPtpTransport().supportsLiveViewRemote()) {
            binding.remoteUnavailableState.setVisibility(View.VISIBLE);
            binding.remoteActiveLayout.setVisibility(View.GONE);
            return;
        }
        binding.remoteUnavailableState.setVisibility(View.GONE);
        binding.remoteActiveLayout.setVisibility(View.VISIBLE);
        if (liveViewActive) return;

        liveViewActive = true;
        app.getThumbnailLoader().setPaused(true);
        liveViewThread = new Thread(this::liveViewLoop, "MyA1-LiveView");
        liveViewThread.setDaemon(true);
        liveViewThread.start();
    }

    private void stopLiveView() {
        liveViewActive = false;
        remoteCommands.clear();
        Thread t = liveViewThread;
        liveViewThread = null;
        if (t != null) {
            t.interrupt();
        }
        app.getThumbnailLoader().setPaused(false);
    }

    private void liveViewLoop() {
        LiveViewBuffer target = new LiveViewBuffer();
        long lastHudMs = 0L;
        long fpsWindowStart = System.currentTimeMillis();
        int fpsFrames = 0;

        while (liveViewActive && app.getPtpTransport().supportsLiveViewRemote()) {
            // Drain any queued shutter/AF/property-write commands first
            boolean ranCommand = false;
            Runnable cmd;
            while ((cmd = remoteCommands.poll()) != null) {
                cmd.run();
                ranCommand = true;
            }

            long now = System.currentTimeMillis();
            if (ranCommand || now - lastHudMs >= 1200L) {
                lastHudMs = now;
                try {
                    SonyRemoteControl.CameraHud hud = app.getPtpTransport().fetchCameraHud();
                    latestHud = hud;
                    runOnUiThread(() -> renderRemoteHud(hud));
                } catch (Exception ignored) {
                }
            }

            if (!liveViewActive) break;

            try {
                var jpeg = app.getPtpTransport().fetchLiveViewFrame(target);
                if (jpeg != null && liveViewActive) {
                    Bitmap frame = BitmapFactory.decodeByteArray(jpeg.data(), jpeg.offset(), jpeg.length());
                    if (frame != null && liveViewActive) {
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
                            if (finalFps != null) {
                                binding.txtLiveFps.setText(finalFps);
                            }
                        });
                    }
                } else {
                    Thread.sleep(40);
                }
            } catch (InterruptedException ie) {
                break;
            } catch (Exception err) {
                try {
                    Thread.sleep(150);
                } catch (InterruptedException ie) {
                    break;
                }
            }
        }
    }

    private void renderRemoteHud(SonyRemoteControl.CameraHud hud) {
        if (hud == null) return;
        binding.btnHudShutter.setText(hud.shutterText());
        binding.btnHudAperture.setText(hud.apertureText());
        binding.btnHudIso.setText(hud.isoText());
        binding.btnHudEv.setText(hud.evText());
        binding.txtRemoteFocusMode.setText(hud.focusModeText());
        String bat = hud.batteryText();
        binding.txtRemoteBattery.setText(bat.isEmpty() ? "" : "🔋 " + bat);
        boolean rec = hud.isRecording();
        binding.txtRemoteRecBadge.setVisibility(rec ? View.VISIBLE : View.GONE);
        binding.btnRemoteRec.setText(rec ? "■ 停止" : "● REC");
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
            Toast.makeText(this, "当前拍摄模式下该参数由机身锁定或不可调", Toast.LENGTH_SHORT).show();
            return;
        }
        activePickerPropCode = propCode;
        binding.remotePickerChipGroup.removeAllViews();
        View selectedChipView = null;
        for (long val : prop.enumValues) {
            Chip chip = new Chip(this);
            chip.setCheckable(true);
            chip.setText(SonyRemoteControl.formatPropValue(propCode, val));
            boolean isCurrent = (val == prop.currentValue);
            chip.setChecked(isCurrent);
            if (isCurrent) selectedChipView = chip;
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
        if (selectedChipView != null) {
            View target = selectedChipView;
            binding.remotePickerScroll.post(() ->
                    binding.remotePickerScroll.smoothScrollTo(Math.max(0, target.getLeft() - 120), 0));
        }
    }

    private void setupCameraTab() {
        binding.btnConnectCamera.setOnClickListener(v -> connectAndScanCamera());

        cameraAdapter = new CameraGridAdapter(
                app.getThumbnailLoader(),
                app.getMediaStoreExporter(),
                new CameraGridAdapter.Listener() {
                    @Override
                    public void onItemClicked(CameraItem.GalleryEntry entry) {
                        startActivity(PhotoViewerActivity.createCameraIntent(MainActivity.this, entry));
                    }

                    @Override
                    public void onSelectionChanged(int selectedCount, boolean selectionMode) {
                        binding.selectionBar.setVisibility(selectionMode ? View.VISIBLE : View.GONE);
                        binding.txtSelectionCount.setText(String.format(Locale.US, "已选 %d 项", selectedCount));
                        updateExportFabVisibility();
                    }
                });

        int spanCount = getResources().getConfiguration().orientation == Configuration.ORIENTATION_LANDSCAPE ? 5 : 3;
        binding.cameraRecyclerView.setLayoutManager(new GridLayoutManager(this, spanCount));
        binding.cameraRecyclerView.setAdapter(cameraAdapter);
        binding.cameraRecyclerView.setItemAnimator(null);

        binding.cameraSwipeRefresh.setOnRefreshListener(() -> {
            if (app.getPtpTransport().isConnected()) {
                rescanConnectedCamera();
            } else {
                binding.cameraSwipeRefresh.setRefreshing(false);
                connectAndScanCamera();
            }
        });

        binding.filterChipGroup.setOnCheckedStateChangeListener((group, checkedIds) -> {
            if (checkedIds.isEmpty()) return;
            int id = checkedIds.get(0);
            if (id == R.id.chipHeif) activeFilter = CameraItem.MediaKind.HEIF;
            else if (id == R.id.chipRaw) activeFilter = CameraItem.MediaKind.RAW;
            else if (id == R.id.chipJpeg) activeFilter = CameraItem.MediaKind.JPEG;
            else if (id == R.id.chipVideo) activeFilter = CameraItem.MediaKind.VIDEO;
            else activeFilter = null;
            applyFilterToGrid();
        });

        binding.chipGroupPairs.setOnCheckedChangeListener((buttonView, isChecked) -> {
            groupRawHeifPairs = isChecked;
            applyFilterToGrid();
        });

        binding.btnSelectAll.setOnClickListener(v -> cameraAdapter.selectAll());
        binding.btnSelectHeifOnly.setOnClickListener(v -> cameraAdapter.selectOnlyHeif());
        binding.btnCancelSelect.setOnClickListener(v -> cameraAdapter.setSelectionMode(false));

        binding.exportFab.setOnClickListener(v -> startBatchExportPrompt());
    }

    private void setupImportedTab() {
        importedAdapter = new ImportedGridAdapter(photo ->
                startActivity(PhotoViewerActivity.createLocalIntent(this, photo)));
        int spanCount = getResources().getConfiguration().orientation == Configuration.ORIENTATION_LANDSCAPE ? 5 : 3;
        binding.importedRecyclerView.setLayoutManager(new GridLayoutManager(this, spanCount));
        binding.importedRecyclerView.setAdapter(importedAdapter);
        binding.importedSwipeRefresh.setOnRefreshListener(this::refreshImportedGallery);
    }

    private void updateExportFabVisibility() {
        boolean show = binding.cameraPage.getVisibility() == View.VISIBLE
                && app.getPtpTransport().isConnected()
                && cameraAdapter.isSelectionMode()
                && !cameraAdapter.getSelectedEntries().isEmpty();
        if (show) {
            int count = cameraAdapter.getSelectedEntries().size();
            binding.exportFab.setText(getString(R.string.action_export_selected, count));
            binding.exportFab.setVisibility(View.VISIBLE);
        } else {
            binding.exportFab.setVisibility(View.GONE);
        }
    }

    private void connectAndScanCamera() {
        if (usbBusy) return;
        usbBusy = true;
        binding.cameraEmptyState.setVisibility(View.GONE);
        binding.cameraConnectedState.setVisibility(View.GONE);
        binding.cameraLoadingState.setVisibility(View.VISIBLE);
        binding.txtLoadingStatus.setText(R.string.status_connecting);
        binding.topAppBar.setSubtitle(R.string.status_connecting);

        usbExecutor.execute(() -> {
            app.getThumbnailLoader().setPaused(true);
            app.getThumbnailLoader().clearPendingQueue();
            try {
                SonyCameraProfiles.Profile profile = app.getPtpTransport().connect(
                        this::ensureUsbPermission,
                        statusMsg -> runOnUiThread(() -> {
                            binding.txtLoadingStatus.setText(statusMsg);
                            binding.topAppBar.setSubtitle(statusMsg);
                        }));
                runOnUiThread(() -> {
                    binding.txtLoadingStatus.setText("已连接 " + profile.displayName + "，正在扫描存储卡…");
                    binding.topAppBar.setSubtitle(profile.displayName + " · 扫描中…");
                });
                CameraItem.Snapshot snapshot = app.getPtpTransport().scanStorage((scanned, total) ->
                        runOnUiThread(() -> binding.txtLoadingStatus.setText(
                                total > 0
                                        ? String.format(Locale.US, "正在读取存储卡 %d / %d…", scanned, total)
                                        : String.format(Locale.US, "正在高速扫描存储卡（已读取 %d 张）…", scanned))));
                app.setCurrentSnapshot(snapshot);
                runOnUiThread(() -> {
                    usbBusy = false;
                    binding.cameraLoadingState.setVisibility(View.GONE);
                    binding.cameraSwipeRefresh.setRefreshing(false);
                    renderSnapshot(snapshot);
                });
            } catch (Exception err) {
                app.getDiagnosticLog().error("usb", "连接/扫描失败：" + err.getMessage());
                app.setCurrentSnapshot(null);
                runOnUiThread(() -> {
                    usbBusy = false;
                    binding.cameraLoadingState.setVisibility(View.GONE);
                    binding.cameraSwipeRefresh.setRefreshing(false);
                    binding.cameraConnectedState.setVisibility(View.GONE);
                    binding.cameraEmptyState.setVisibility(View.VISIBLE);
                    binding.topAppBar.setTitle("Sony A1");
                    binding.topAppBar.setSubtitle(R.string.status_disconnected);
                    scheduleUsbAutoWatch(1500L);
                    Snackbar.make(binding.rootCoordinator,
                            err.getMessage() != null ? err.getMessage() : "连接相机失败",
                            Snackbar.LENGTH_LONG).show();
                });
            } finally {
                app.getThumbnailLoader().setPaused(false);
            }
        });
    }

    private void rescanConnectedCamera() {
        if (usbBusy) return;
        usbBusy = true;
        binding.cameraSwipeRefresh.setRefreshing(true);
        usbExecutor.execute(() -> {
            app.getThumbnailLoader().setPaused(true);
            app.getThumbnailLoader().clearPendingQueue();
            try {
                CameraItem.Snapshot snapshot = app.getPtpTransport().scanStorage(null);
                app.setCurrentSnapshot(snapshot);
                runOnUiThread(() -> {
                    usbBusy = false;
                    binding.cameraSwipeRefresh.setRefreshing(false);
                    renderSnapshot(snapshot);
                });
            } catch (Exception err) {
                app.getDiagnosticLog().error("storage", "刷新失败：" + err.getMessage());
                runOnUiThread(() -> {
                    usbBusy = false;
                    binding.cameraSwipeRefresh.setRefreshing(false);
                    scheduleUsbAutoWatch(500L);
                    Snackbar.make(binding.rootCoordinator,
                            "刷新失败：" + err.getMessage(), Snackbar.LENGTH_LONG).show();
                });
            } finally {
                app.getThumbnailLoader().setPaused(false);
            }
        });
    }

    private void disconnectCamera(boolean userInitiated) {
        stopLiveView();
        app.getThumbnailLoader().clearPendingQueue();
        if (!userInitiated) {
            app.getPtpTransport().forceDisconnect("检测到 USB 物理断开，已主动释放软件连接");
            app.setCurrentSnapshot(null);
            usbBusy = false;
            runOnUiThread(() -> resetUiToDisconnected(false));
            return;
        }
        usbExecutor.execute(() -> {
            app.getPtpTransport().disconnect();
            app.setCurrentSnapshot(null);
            runOnUiThread(() -> {
                usbBusy = false;
                resetUiToDisconnected(true);
            });
        });
    }

    private void resetUiToDisconnected(boolean userInitiated) {
        if (cameraAdapter != null) {
            cameraAdapter.setSelectionMode(false);
        }
        binding.cameraSwipeRefresh.setRefreshing(false);
        binding.cameraConnectedState.setVisibility(View.GONE);
        binding.cameraLoadingState.setVisibility(View.GONE);
        binding.cameraEmptyState.setVisibility(View.VISIBLE);
        binding.remoteActiveLayout.setVisibility(View.GONE);
        binding.remoteUnavailableState.setVisibility(View.VISIBLE);
        binding.topAppBar.setTitle("Sony A1");
        binding.topAppBar.setSubtitle(R.string.status_disconnected);
        updateExportFabVisibility();
        if (userInitiated) {
            Snackbar.make(binding.rootCoordinator, "已断开相机连接", Snackbar.LENGTH_SHORT).show();
        } else {
            scheduleUsbAutoWatch(1200L);
        }
    }

    private void renderSnapshot(CameraItem.Snapshot snapshot) {
        binding.cameraEmptyState.setVisibility(View.GONE);
        binding.cameraConnectedState.setVisibility(View.VISIBLE);

        StringBuilder volNames = new StringBuilder();
        for (int i = 0; i < snapshot.volumes.size(); i++) {
            if (i > 0) volNames.append("/");
            volNames.append(snapshot.volumes.get(i).name.replace("卡槽 ", "槽"));
        }
        String mergedTitle = volNames.length() > 0
                ? snapshot.cameraName + " · " + volNames
                : snapshot.cameraName;
        binding.topAppBar.setTitle(mergedTitle);
        binding.txtStorageTitle.setText(mergedTitle);
        binding.txtTransportBadge.setText(app.getPtpTransport().getShortBadgeLabel());

        long cap = snapshot.totalCapacityBytes();
        long free = snapshot.totalFreeBytes();
        int heifCount = snapshot.countByKind(CameraItem.MediaKind.HEIF);
        int rawCount = snapshot.countByKind(CameraItem.MediaKind.RAW);
        int jpgCount = snapshot.countByKind(CameraItem.MediaKind.JPEG);
        int videoCount = snapshot.countByKind(CameraItem.MediaKind.VIDEO);

        String stats = String.format(
                Locale.US,
                "共 %d 项（HEIF %d · RAW %d · JPG %d · 视频 %d）",
                snapshot.photos.size(), heifCount, rawCount, jpgCount, videoCount);
        String barSubtitle = String.format(
                Locale.US,
                "%d 项 · %s",
                snapshot.photos.size(),
                app.getPtpTransport().getShortBadgeLabel());
        if (cap > 0) {
            long used = Math.max(0L, cap - free);
            int pct = (int) Math.min(100, (used * 100L) / cap);
            binding.storageProgress.setVisibility(View.VISIBLE);
            binding.storageProgress.setProgress(pct);
            String freeStr = CameraItem.formatBytes(free);
            stats += "  ·  可用 " + freeStr;
            barSubtitle += " · 余 " + freeStr;
        } else {
            binding.storageProgress.setVisibility(View.GONE);
        }
        binding.topAppBar.setSubtitle(barSubtitle);
        binding.txtStorageStats.setText(stats);

        binding.chipAll.setText(String.format(Locale.US, "全部 (%d)", snapshot.photos.size()));
        binding.chipHeif.setText(String.format(Locale.US, "HEIF (%d)", heifCount));
        binding.chipRaw.setText(String.format(Locale.US, "RAW (%d)", rawCount));
        binding.chipJpeg.setText(String.format(Locale.US, "JPEG (%d)", jpgCount));
        binding.chipVideo.setText(String.format(Locale.US, "视频 (%d)", videoCount));

        applyFilterToGrid();
    }

    private void applyFilterToGrid() {
        CameraItem.Snapshot snapshot = app.getCurrentSnapshot();
        if (snapshot == null) return;
        binding.chipGroupPairs.setVisibility(activeFilter == null ? View.VISIBLE : View.GONE);
        List<CameraItem.GalleryEntry> entries = CameraItem.buildEntries(
                snapshot.photos, activeFilter, groupRawHeifPairs);
        app.setActiveGalleryEntries(entries);
        cameraAdapter.submitData(snapshot, entries);
    }

    private void startBatchExportPrompt() {
        List<CameraItem.GalleryEntry> selected = cameraAdapter.getSelectedEntries();
        if (selected.isEmpty()) return;

        List<CameraItem.Photo> primary = new ArrayList<>();
        List<CameraItem.Photo> raw = new ArrayList<>();
        List<CameraItem.Photo> all = new ArrayList<>();
        boolean hasHeif = false;
        for (CameraItem.GalleryEntry entry : selected) {
            primary.add(entry.primary);
            all.add(entry.primary);
            if (entry.primary.kind == CameraItem.MediaKind.HEIF) hasHeif = true;
            if (entry.primary.kind == CameraItem.MediaKind.RAW) raw.add(entry.primary);
            if (entry.companionRaw != null) {
                raw.add(entry.companionRaw);
                all.add(entry.companionRaw);
            }
        }
        List<String> labels = new ArrayList<>();
        List<Runnable> actions = new ArrayList<>();
        labels.add(primary.size() == all.size() ? "无损导入原片" : "无损导入 HEIF / JPG");
        actions.add(() -> runBatchExport(primary, false));
        if (!raw.isEmpty() && raw.size() < all.size()) {
            labels.add("无损导入 RAW");
            actions.add(() -> runBatchExport(raw, false));
        }
        if (primary.size() != all.size()) {
            labels.add("无损导入全部（含 RAW）");
            actions.add(() -> runBatchExport(all, false));
        }
        if (hasHeif && Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            labels.add("转存 10bit HEIC");
            actions.add(() -> runBatchExport(primary, true));
        }
        if (actions.size() == 1) {
            actions.get(0).run();
            return;
        }
        new MaterialAlertDialogBuilder(this)
                .setTitle("批量导入方式")
                .setItems(labels.toArray(new String[0]), (d, which) -> actions.get(which).run())
                .setNegativeButton("取消", null)
                .show();
    }

    private void runBatchExport(List<CameraItem.Photo> queue, boolean transcodeHeifTo10BitHeic) {
        if (queue.isEmpty()) return;

        View dialogView = LayoutInflater.from(this).inflate(R.layout.dialog_export_progress, null);
        TextView txtFile = dialogView.findViewById(R.id.txtExportFile);
        LinearProgressIndicator progressBar = dialogView.findViewById(R.id.exportProgressBar);
        TextView txtDetail = dialogView.findViewById(R.id.txtExportDetail);

        AtomicBoolean cancelled = new AtomicBoolean(false);
        AlertDialog dialog = new MaterialAlertDialogBuilder(this)
                .setTitle(transcodeHeifTo10BitHeic ? "正在转存 10-bit HEIC 至相册" : "正在无损导出至相册")
                .setView(dialogView)
                .setCancelable(false)
                .setNegativeButton("取消", (d, w) -> cancelled.set(true))
                .show();

        usbExecutor.execute(() -> {
            app.getThumbnailLoader().setPaused(true);
            int exported = 0;
            int failed = 0;
            long batchStartNs = System.nanoTime();
            long batchBytes = 0L;

            try (MediaStoreExporter.HeicBatch batch = app.getMediaStoreExporter().new HeicBatch(cancelled)) {
                for (int i = 0; i < queue.size(); i++) {
                    if (cancelled.get()) break;
                    CameraItem.Photo photo = queue.get(i);
                    int index = i + 1;
                    long fileStartBytes = batchBytes;
                    boolean convertThis = transcodeHeifTo10BitHeic && photo.kind == CameraItem.MediaKind.HEIF;
                    runOnUiThread(() -> {
                        txtFile.setText(photo.filename + " → "
                                + (convertThis ? "10bit HEIC" : photo.exportFilename()));
                        progressBar.setProgress(0);
                        txtDetail.setText(String.format(Locale.US, "第 %d / %d 个 · 正在读取原片…", index, queue.size()));
                    });

                    try {
                        if (convertThis) {
                            CameraItem.Photo next = index < queue.size() ? queue.get(index) : null;
                            if (next != null && next.kind != CameraItem.MediaKind.HEIF) next = null;
                            batch.export(
                                    photo,
                                    app.getPreviewDiskCache().getFile(photo.uniqueFileKey(), ".heif"),
                                    next,
                                    next == null ? null : app.getPreviewDiskCache().getFile(next.uniqueFileKey(), ".heif"),
                                    (written, total) -> {
                                        int pct = total > 0 ? (int) Math.min(50, (written * 50L) / total) : 0;
                                        runOnUiThread(() -> {
                                            progressBar.setProgress(pct);
                                            txtDetail.setText(String.format(
                                                    Locale.US, "第 %d / %d 个 · 拉取原片 %d%%",
                                                    index, queue.size(), pct * 2));
                                        });
                                    },
                                    (doneTiles, totalTiles) -> {
                                        if (doneTiles != totalTiles && doneTiles % 8 != 0) return;
                                        int pct = totalTiles > 0 ? 50 + (doneTiles * 50) / totalTiles : 50;
                                        runOnUiThread(() -> {
                                            progressBar.setProgress(pct);
                                            String stage = totalTiles == 0 ? "正在解码原片…"
                                                    : doneTiles == totalTiles ? "正在保存到相册…"
                                                    : "正在编码 HEIC " + doneTiles * 100 / totalTiles + "%";
                                            txtDetail.setText(String.format(Locale.US, "第 %d / %d 个 · %s",
                                                    index, queue.size(), stage));
                                        });
                                    });
                        } else {
                            app.getMediaStoreExporter().exportPhotoLossless(
                                    photo,
                                    (written, total) -> {
                                        double elapsedSec = Math.max(0.05, (System.nanoTime() - batchStartNs) / 1_000_000_000.0);
                                        double speedMb = ((fileStartBytes + written) / (1024.0 * 1024.0)) / elapsedSec;
                                        int pct = total > 0 ? (int) Math.min(100, (written * 100L) / total) : 0;
                                        runOnUiThread(() -> {
                                            progressBar.setProgress(pct);
                                            txtDetail.setText(String.format(
                                                    Locale.US,
                                                    "第 %d / %d 个 · %d%% · %.1f MB/s",
                                                    index, queue.size(), pct, speedMb));
                                        });
                                    },
                                    cancelled);
                        }
                        batchBytes += photo.sizeBytes;
                        exported++;
                    } catch (PtpTransport.CancelledException ce) {
                        break;
                    } catch (Exception err) {
                        if (cancelled.get()) break;
                        failed++;
                        app.getDiagnosticLog().error("export", photo.filename + " 导出失败：" + err.getMessage());
                        if (!app.getPtpTransport().isConnected()) break;
                    }
                }
            }
            double elapsedSeconds = (System.nanoTime() - batchStartNs) / 1e9;
            app.getDiagnosticLog().info("export", String.format(Locale.US, "批量完成 %d 张，耗时 %.2fs",
                    exported, elapsedSeconds));
            app.getThumbnailLoader().setPaused(false);
            int finalExported = exported;
            int finalFailed = failed;
            boolean wasCancelled = cancelled.get();

            runOnUiThread(() -> {
                dialog.dismiss();
                cameraAdapter.setSelectionMode(false);
                cameraAdapter.notifyDataSetChanged();
                String msg;
                if (finalFailed > 0 && !app.getPtpTransport().isConnected()) {
                    msg = "USB 连接中断，已完成 " + finalExported + " 个，正在重新连接…";
                    scheduleUsbAutoWatch(500L);
                } else if (wasCancelled) {
                    msg = String.format(Locale.US, "已取消导出（已完成 %d 个）", finalExported);
                } else if (finalFailed > 0) {
                    msg = String.format(Locale.US, "完成 %d 个，失败 %d 个（可在诊断日志查看详情）",
                            finalExported, finalFailed);
                } else {
                    msg = String.format(Locale.US, "已保存 %d 个文件至 Pictures/MyA1，耗时 %.1f 秒", finalExported, elapsedSeconds);
                }
                Snackbar.make(binding.rootCoordinator, msg, Snackbar.LENGTH_LONG).show();
            });
        });
    }

    private void ensureReadMediaPermissionThenLoad() {
        String perm = Build.VERSION.SDK_INT >= 33
                ? Manifest.permission.READ_MEDIA_IMAGES
                : Manifest.permission.READ_EXTERNAL_STORAGE;
        if (ContextCompat.checkSelfPermission(this, perm) == PackageManager.PERMISSION_GRANTED) {
            refreshImportedGallery();
        } else {
            mediaPermissionLauncher.launch(perm);
        }
    }

    private void refreshImportedGallery() {
        binding.importedSwipeRefresh.setRefreshing(true);
        localExecutor.execute(() -> {
            List<ImportedGalleryRepository.LocalPhoto> list =
                    app.getImportedGalleryRepository().loadImportedPhotos();
            runOnUiThread(() -> {
                binding.importedSwipeRefresh.setRefreshing(false);
                importedAdapter.submitList(list);
                binding.importedEmptyState.setVisibility(list.isEmpty() ? View.VISIBLE : View.GONE);
            });
        });
    }

    /**
     * Battle-tested Android 13/14/15 USB permission helper (adapted from ZENCHE MIT).
     * Uses UsbManager.hasPermission(device) as source of truth to avoid OEM PendingIntent quirks.
     */
    private boolean ensureUsbPermission(UsbManager manager, UsbDevice device) throws Exception {
        if (manager.hasPermission(device)) return true;
        String permissionAction = USB_PERMISSION_ACTION + "." + device.getDeviceId() + "." + UUID.randomUUID();
        CountDownLatch latch = new CountDownLatch(1);
        AtomicBoolean granted = new AtomicBoolean(false);
        AtomicBoolean registered = new AtomicBoolean(false);
        AtomicReference<RuntimeException> requestError = new AtomicReference<>();

        BroadcastReceiver receiver = new BroadcastReceiver() {
            @Override
            public void onReceive(Context context, Intent intent) {
                if (!permissionAction.equals(intent.getAction())) return;
                granted.set(manager.hasPermission(device));
                latch.countDown();
            }
        };

        runOnUiThread(() -> {
            try {
                IntentFilter filter = new IntentFilter(permissionAction);
                if (Build.VERSION.SDK_INT >= 33) {
                    registerReceiver(receiver, filter, Context.RECEIVER_EXPORTED);
                } else {
                    registerReceiver(receiver, filter);
                }
                registered.set(true);
                PendingIntent pendingIntent = PendingIntent.getBroadcast(
                        this,
                        device.getDeviceId(),
                        new Intent(permissionAction).setPackage(getPackageName()),
                        PendingIntent.FLAG_CANCEL_CURRENT | PendingIntent.FLAG_IMMUTABLE);
                manager.requestPermission(device, pendingIntent);
            } catch (RuntimeException err) {
                requestError.set(err);
                latch.countDown();
            }
        });

        boolean finished = false;
        long deadline = System.currentTimeMillis() + 35_000L;
        while (!finished && System.currentTimeMillis() < deadline) {
            if (manager.hasPermission(device)) {
                granted.set(true);
                break;
            }
            long remaining = deadline - System.currentTimeMillis();
            finished = latch.await(Math.min(250L, Math.max(1L, remaining)), TimeUnit.MILLISECONDS);
        }
        if (manager.hasPermission(device)) granted.set(true);

        runOnUiThread(() -> {
            if (!registered.get()) return;
            try {
                unregisterReceiver(receiver);
            } catch (IllegalArgumentException ignored) {
            }
        });

        if (requestError.get() != null) {
            throw new Exception("无法请求 USB 权限：" + requestError.get().getMessage());
        }
        return granted.get();
    }
}
