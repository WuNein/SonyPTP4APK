package com.mya1.transfer.ui;

import android.content.res.ColorStateList;
import android.view.LayoutInflater;
import android.view.View;
import android.view.ViewGroup;
import android.widget.ImageView;
import android.widget.TextView;

import androidx.annotation.NonNull;
import androidx.core.content.ContextCompat;
import androidx.recyclerview.widget.RecyclerView;

import com.google.android.material.card.MaterialCardView;
import com.google.android.material.color.MaterialColors;
import com.mya1.transfer.R;
import com.mya1.transfer.cache.ThumbnailLoader;
import com.mya1.transfer.export.MediaStoreExporter;
import com.mya1.transfer.ptp.CameraItem;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

/**
 * 3-column Material 3 camera card photo grid adapter.
 * Cancels offscreen thumbnail requests in onViewRecycled (LIFO offscreen cancellation)
 * and shares thumbnail cache keys across RAW+HEIF pairs.
 */
public final class CameraGridAdapter extends RecyclerView.Adapter<CameraGridAdapter.PhotoViewHolder> {

    public interface Listener {
        void onItemClicked(CameraItem.GalleryEntry entry);
        void onSelectionChanged(int selectedCount, boolean selectionMode);
    }

    private final ThumbnailLoader thumbnailLoader;
    private final MediaStoreExporter exporter;
    private final Listener listener;

    private CameraItem.Snapshot snapshot;
    private final List<CameraItem.GalleryEntry> entries = new ArrayList<>();
    private final Set<Long> selectedPrimaryHandles = new HashSet<>();
    private boolean selectionMode = false;

    public CameraGridAdapter(
            ThumbnailLoader thumbnailLoader,
            MediaStoreExporter exporter,
            Listener listener) {
        this.thumbnailLoader = thumbnailLoader;
        this.exporter = exporter;
        this.listener = listener;
        setHasStableIds(true);
    }

    public void submitData(CameraItem.Snapshot snapshot, List<CameraItem.GalleryEntry> newEntries) {
        this.snapshot = snapshot;
        entries.clear();
        entries.addAll(newEntries);
        // Retain only still-visible selected handles
        Set<Long> valid = new HashSet<>();
        for (CameraItem.GalleryEntry entry : entries) {
            if (selectedPrimaryHandles.contains(entry.primary.handle)) {
                valid.add(entry.primary.handle);
            }
        }
        selectedPrimaryHandles.clear();
        selectedPrimaryHandles.addAll(valid);
        notifyDataSetChanged();
        listener.onSelectionChanged(selectedPrimaryHandles.size(), selectionMode);
    }

    public boolean isSelectionMode() {
        return selectionMode;
    }

    public void setSelectionMode(boolean enabled) {
        if (this.selectionMode == enabled) return;
        this.selectionMode = enabled;
        if (!enabled) {
            selectedPrimaryHandles.clear();
        }
        notifyDataSetChanged();
        listener.onSelectionChanged(selectedPrimaryHandles.size(), selectionMode);
    }

    public void selectAll() {
        selectionMode = true;
        selectedPrimaryHandles.clear();
        for (CameraItem.GalleryEntry entry : entries) {
            selectedPrimaryHandles.add(entry.primary.handle);
        }
        notifyDataSetChanged();
        listener.onSelectionChanged(selectedPrimaryHandles.size(), selectionMode);
    }

    public void selectOnlyHeif() {
        selectionMode = true;
        selectedPrimaryHandles.clear();
        for (CameraItem.GalleryEntry entry : entries) {
            if (entry.primary.kind == CameraItem.MediaKind.HEIF) {
                selectedPrimaryHandles.add(entry.primary.handle);
            }
        }
        notifyDataSetChanged();
        listener.onSelectionChanged(selectedPrimaryHandles.size(), selectionMode);
    }

    public List<CameraItem.GalleryEntry> getSelectedEntries() {
        List<CameraItem.GalleryEntry> result = new ArrayList<>();
        for (CameraItem.GalleryEntry entry : entries) {
            if (selectedPrimaryHandles.contains(entry.primary.handle)) {
                result.add(entry);
            }
        }
        return result;
    }

    @Override
    public long getItemId(int position) {
        return entries.get(position).primary.handle;
    }

    @NonNull
    @Override
    public PhotoViewHolder onCreateViewHolder(@NonNull ViewGroup parent, int viewType) {
        View view = LayoutInflater.from(parent.getContext())
                .inflate(R.layout.item_photo_grid, parent, false);
        return new PhotoViewHolder(view);
    }

    @Override
    public void onBindViewHolder(@NonNull PhotoViewHolder holder, int position) {
        CameraItem.GalleryEntry entry = entries.get(position);
        CameraItem.Photo primary = entry.primary;
        String deviceId = snapshot != null ? snapshot.deviceId : "usb";
        String sharedKey = primary.sharedThumbKey(deviceId);
        CameraItem.Photo thumbPhoto = snapshot != null
                ? snapshot.preferredThumbPhotoFor(primary)
                : primary;

        thumbnailLoader.loadInto(holder.imgThumb, sharedKey, thumbPhoto);

        holder.txtFormatBadge.setText(entry.badgeText());
        int badgeColorRes;
        if (entry.isPaired()) {
            badgeColorRes = R.color.badge_pair_bg;
        } else if (primary.kind == CameraItem.MediaKind.HEIF) {
            badgeColorRes = R.color.badge_heif_bg;
        } else if (primary.kind == CameraItem.MediaKind.RAW) {
            badgeColorRes = R.color.badge_raw_bg;
        } else if (primary.kind == CameraItem.MediaKind.VIDEO) {
            badgeColorRes = R.color.badge_video_bg;
        } else {
            badgeColorRes = R.color.badge_jpg_bg;
        }
        holder.txtFormatBadge.setBackgroundTintList(
                ColorStateList.valueOf(ContextCompat.getColor(holder.itemView.getContext(), badgeColorRes)));

        holder.txtFilename.setText(primary.baseStem);

        boolean exported = exporter.isAlreadyExported(primary);
        boolean selected = selectedPrimaryHandles.contains(primary.handle);

        holder.imgExportedBadge.setVisibility(exported && !selected ? View.VISIBLE : View.GONE);
        holder.selectionOverlay.setVisibility(selected ? View.VISIBLE : View.GONE);
        holder.imgSelectedCheck.setVisibility(selected ? View.VISIBLE : View.GONE);

        int strokeColor = selected
                ? MaterialColors.getColor(holder.cardRoot, com.google.android.material.R.attr.colorPrimary)
                : android.graphics.Color.TRANSPARENT;
        holder.cardRoot.setStrokeColor(strokeColor);

        holder.itemView.setOnClickListener(v -> {
            if (selectionMode) {
                toggleSelection(primary.handle, holder.getBindingAdapterPosition());
            } else {
                listener.onItemClicked(entry);
            }
        });

        holder.itemView.setOnLongClickListener(v -> {
            if (!selectionMode) {
                selectionMode = true;
                selectedPrimaryHandles.add(primary.handle);
                notifyDataSetChanged();
                listener.onSelectionChanged(selectedPrimaryHandles.size(), true);
            } else {
                toggleSelection(primary.handle, holder.getBindingAdapterPosition());
            }
            return true;
        });
    }

    @Override
    public void onViewRecycled(@NonNull PhotoViewHolder holder) {
        super.onViewRecycled(holder);
        // LIFO offscreen cancellation: drop queued USB GetThumb immediately
        thumbnailLoader.cancelForView(holder.imgThumb);
        holder.imgThumb.setImageDrawable(null);
    }

    @Override
    public int getItemCount() {
        return entries.size();
    }

    private void toggleSelection(long handle, int position) {
        if (!selectedPrimaryHandles.remove(handle)) {
            selectedPrimaryHandles.add(handle);
        }
        if (position != RecyclerView.NO_POSITION) {
            notifyItemChanged(position);
        }
        listener.onSelectionChanged(selectedPrimaryHandles.size(), selectionMode);
    }

    static final class PhotoViewHolder extends RecyclerView.ViewHolder {
        final MaterialCardView cardRoot;
        final ImageView imgThumb;
        final TextView txtFormatBadge;
        final ImageView imgExportedBadge;
        final View selectionOverlay;
        final ImageView imgSelectedCheck;
        final TextView txtFilename;

        PhotoViewHolder(@NonNull View itemView) {
            super(itemView);
            cardRoot = itemView.findViewById(R.id.cardRoot);
            imgThumb = itemView.findViewById(R.id.imgThumb);
            txtFormatBadge = itemView.findViewById(R.id.txtFormatBadge);
            imgExportedBadge = itemView.findViewById(R.id.imgExportedBadge);
            selectionOverlay = itemView.findViewById(R.id.selectionOverlay);
            imgSelectedCheck = itemView.findViewById(R.id.imgSelectedCheck);
            txtFilename = itemView.findViewById(R.id.txtFilename);
        }
    }
}
