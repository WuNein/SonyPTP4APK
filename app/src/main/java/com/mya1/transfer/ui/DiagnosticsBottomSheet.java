package com.mya1.transfer.ui;

import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Context;
import android.os.Bundle;
import android.view.LayoutInflater;
import android.view.View;
import android.view.ViewGroup;
import android.widget.TextView;
import android.widget.Toast;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;

import com.google.android.material.bottomsheet.BottomSheetDialogFragment;
import com.mya1.transfer.MyA1Application;
import com.mya1.transfer.R;

/** Material 3 Modal Bottom Sheet showing USB transport state, 48 MiB cache metrics, and logs. */
public final class DiagnosticsBottomSheet extends BottomSheetDialogFragment {

    @Nullable
    @Override
    public View onCreateView(
            @NonNull LayoutInflater inflater,
            @Nullable ViewGroup container,
            @Nullable Bundle savedInstanceState) {
        return inflater.inflate(R.layout.bottom_sheet_diagnostics, container, false);
    }

    @Override
    public void onViewCreated(@NonNull View view, @Nullable Bundle savedInstanceState) {
        super.onViewCreated(view, savedInstanceState);
        MyA1Application app = (MyA1Application) requireActivity().getApplication();

        TextView txtTransport = view.findViewById(R.id.txtDiagTransport);
        TextView txtThumbCache = view.findViewById(R.id.txtDiagThumbCache);
        TextView txtPreviewCache = view.findViewById(R.id.txtDiagPreviewCache);
        TextView txtLogs = view.findViewById(R.id.txtDiagLogs);

        Runnable refreshMetrics = () -> {
            txtTransport.setText("相机连接：" + app.getPtpTransport().getCameraName()
                    + " · 传输模式：" + app.getPtpTransport().getTransportSummary());
            txtThumbCache.setText("缩略图磁盘缓存 (48 MiB 上限)："
                    + app.getThumbDiskCache().summaryText());
            txtPreviewCache.setText("全屏预览缓存："
                    + app.getPreviewDiskCache().summaryText());
            String formatted = app.getDiagnosticLog().formatAll();
            txtLogs.setText(formatted.isEmpty() ? "暂无诊断日志。" : formatted);
        };
        refreshMetrics.run();

        view.findViewById(R.id.btnClearCache).setOnClickListener(v -> {
            app.getThumbnailLoader().clearAllCaches();
            app.getPreviewDiskCache().clear();
            app.getDiagnosticLog().info("cache", "已手动清空缩略图与预览缓存");
            refreshMetrics.run();
            Toast.makeText(requireContext(), "缓存已清空", Toast.LENGTH_SHORT).show();
        });

        view.findViewById(R.id.btnCopyLogs).setOnClickListener(v -> {
            ClipboardManager cm = (ClipboardManager) requireContext()
                    .getSystemService(Context.CLIPBOARD_SERVICE);
            if (cm != null) {
                cm.setPrimaryClip(ClipData.newPlainText(
                        "MyA1 USB Diagnostics",
                        app.getDiagnosticLog().formatAll()));
                Toast.makeText(requireContext(), "已复制诊断日志", Toast.LENGTH_SHORT).show();
            }
        });
    }
}
