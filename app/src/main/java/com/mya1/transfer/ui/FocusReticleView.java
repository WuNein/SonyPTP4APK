package com.mya1.transfer.ui;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.util.AttributeSet;
import android.view.View;

/** Draws an animated Sony-style AF focus bracket reticle at the tapped viewfinder coordinates. */
public final class FocusReticleView extends View {
    private final Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private float focusX = -1f;
    private float focusY = -1f;
    private boolean confirmed = false;

    public FocusReticleView(Context context) {
        this(context, null);
    }

    public FocusReticleView(Context context, AttributeSet attrs) {
        this(context, attrs, 0);
    }

    public FocusReticleView(Context context, AttributeSet attrs, int defStyleAttr) {
        super(context, attrs, defStyleAttr);
        paint.setStyle(Paint.Style.STROKE);
        paint.setStrokeWidth(5f);
        paint.setStrokeCap(Paint.Cap.SQUARE);
    }

    public void showFocusPoint(float viewX, float viewY, boolean locked) {
        animate().cancel();
        this.focusX = viewX;
        this.focusY = viewY;
        this.confirmed = locked;
        setAlpha(1f);
        invalidate();
        removeCallbacks(fadeOutRunnable);
        if (locked) {
            postDelayed(fadeOutRunnable, 1600L);
        }
    }

    public void clearFocusPoint() {
        removeCallbacks(fadeOutRunnable);
        animate().cancel();
        this.focusX = -1f;
        this.focusY = -1f;
        invalidate();
    }

    private final Runnable fadeOutRunnable = () ->
            animate().alpha(0f).setDuration(300).withEndAction(this::clearFocusPoint).start();

    @Override
    protected void onDraw(Canvas canvas) {
        super.onDraw(canvas);
        if (focusX < 0 || focusY < 0) return;

        paint.setColor(confirmed ? Color.parseColor("#69F0AE") : Color.parseColor("#FFD54F"));
        float half = 44f;
        float arm = 16f;
        float l = focusX - half;
        float t = focusY - half;
        float r = focusX + half;
        float b = focusY + half;

        // 4 corner brackets
        canvas.drawLine(l, t, l + arm, t, paint);
        canvas.drawLine(l, t, l, t + arm, paint);

        canvas.drawLine(r - arm, t, r, t, paint);
        canvas.drawLine(r, t, r, t + arm, paint);

        canvas.drawLine(l, b, l + arm, b, paint);
        canvas.drawLine(l, b - arm, l, b, paint);

        canvas.drawLine(r - arm, b, r, b, paint);
        canvas.drawLine(r, b - arm, r, b, paint);

        // Tiny center crosshair dot
        canvas.drawPoint(focusX, focusY, paint);
    }
}
