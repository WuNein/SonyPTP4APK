package com.mya1.transfer.ui;

import android.content.ContentResolver;
import android.content.res.ColorStateList;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.os.Build;
import android.os.Handler;
import android.os.Looper;
import android.util.LruCache;
import android.util.Size;
import android.view.LayoutInflater;
import android.view.View;
import android.view.ViewGroup;
import android.widget.ImageView;
import android.widget.TextView;

import androidx.annotation.NonNull;
import androidx.core.content.ContextCompat;
import androidx.recyclerview.widget.RecyclerView;

import com.mya1.transfer.R;
import com.mya1.transfer.export.ImportedGalleryRepository;
import com.mya1.transfer.ptp.CameraItem;

import java.io.InputStream;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/** 3-column grid adapter for locally exported photos in Pictures/MyA1. */
public final class ImportedGridAdapter extends RecyclerView.Adapter<ImportedGridAdapter.LocalHolder> {

    public interface Listener {
        void onLocalPhotoClicked(ImportedGalleryRepository.LocalPhoto photo);
    }

    private final Listener listener;
    private final List<ImportedGalleryRepository.LocalPhoto> items = new ArrayList<>();
    private final ExecutorService executor = Executors.newFixedThreadPool(2);
    private final Handler mainHandler = new Handler(Looper.getMainLooper());
    private final LruCache<String, Bitmap> thumbCache = new LruCache<String, Bitmap>(16 * 1024) {
        @Override
        protected int sizeOf(String key, Bitmap value) {
            return value.getByteCount() / 1024;
        }
    };

    public ImportedGridAdapter(Listener listener) {
        this.listener = listener;
    }

    public void submitList(List<ImportedGalleryRepository.LocalPhoto> newItems) {
        items.clear();
        items.addAll(newItems);
        notifyDataSetChanged();
    }

    @NonNull
    @Override
    public LocalHolder onCreateViewHolder(@NonNull ViewGroup parent, int viewType) {
        View view = LayoutInflater.from(parent.getContext())
                .inflate(R.layout.item_photo_grid, parent, false);
        return new LocalHolder(view);
    }

    @Override
    public void onBindViewHolder(@NonNull LocalHolder holder, int position) {
        ImportedGalleryRepository.LocalPhoto photo = items.get(position);
        String key = photo.uri.toString();
        holder.imgThumb.setTag(key);

        holder.txtFormatBadge.setText(photo.kind.shortLabel);
        int colorRes = photo.kind == CameraItem.MediaKind.HEIF
                ? R.color.badge_heif_bg
                : photo.kind == CameraItem.MediaKind.RAW
                ? R.color.badge_raw_bg
                : photo.kind == CameraItem.MediaKind.VIDEO
                ? R.color.badge_video_bg
                : R.color.badge_jpg_bg;
        holder.txtFormatBadge.setBackgroundTintList(
                ColorStateList.valueOf(ContextCompat.getColor(holder.itemView.getContext(), colorRes)));
        holder.txtFilename.setText(photo.displayName);

        Bitmap cached = thumbCache.get(key);
        if (cached != null) {
            holder.imgThumb.setImageBitmap(cached);
        } else {
            holder.imgThumb.setImageDrawable(null);
            ContentResolver resolver = holder.itemView.getContext().getContentResolver();
            executor.execute(() -> {
                Bitmap bmp = loadLocalThumb(resolver, photo);
                if (bmp != null) {
                    thumbCache.put(key, bmp);
                    mainHandler.post(() -> {
                        if (key.equals(holder.imgThumb.getTag())) {
                            holder.imgThumb.setImageBitmap(bmp);
                        }
                    });
                }
            });
        }

        holder.itemView.setOnClickListener(v -> listener.onLocalPhotoClicked(photo));
    }

    private static Bitmap loadLocalThumb(
            ContentResolver resolver,
            ImportedGalleryRepository.LocalPhoto photo) {
        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                return resolver.loadThumbnail(photo.uri, new Size(360, 360), null);
            }
            try (InputStream is = resolver.openInputStream(photo.uri)) {
                if (is == null) return null;
                BitmapFactory.Options opts = new BitmapFactory.Options();
                opts.inSampleSize = 4;
                return BitmapFactory.decodeStream(is, null, opts);
            }
        } catch (Exception ignored) {
            return null;
        }
    }

    @Override
    public int getItemCount() {
        return items.size();
    }

    static final class LocalHolder extends RecyclerView.ViewHolder {
        final ImageView imgThumb;
        final TextView txtFormatBadge;
        final TextView txtFilename;

        LocalHolder(@NonNull View itemView) {
            super(itemView);
            imgThumb = itemView.findViewById(R.id.imgThumb);
            txtFormatBadge = itemView.findViewById(R.id.txtFormatBadge);
            txtFilename = itemView.findViewById(R.id.txtFilename);
        }
    }
}
