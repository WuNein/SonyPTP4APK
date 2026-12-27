package com.mya1.transfer.ui;

import android.content.Context;
import android.graphics.Matrix;
import android.graphics.PointF;
import android.graphics.drawable.Drawable;
import android.util.AttributeSet;
import android.view.GestureDetector;
import android.view.MotionEvent;
import android.view.ScaleGestureDetector;

import androidx.appcompat.widget.AppCompatImageView;

/** Lightweight pinch-to-zoom, double-tap zoom, and pan ImageView for fullscreen HEIF review. */
public final class ZoomImageView extends AppCompatImageView {
    private static final float MIN_SCALE = 1.0f;
    private static final float MID_SCALE = 2.5f;
    private static final float MAX_SCALE = 6.0f;

    private final Matrix drawMatrix = new Matrix();
    private final float[] matrixValues = new float[9];
    private final PointF lastTouch = new PointF();

    private float baseScale = 1.0f;
    private float currentZoom = 1.0f;
    private boolean dragging = false;

    private final ScaleGestureDetector scaleDetector;
    private final GestureDetector gestureDetector;

    public interface OnSwipeListener {
        void onSwipeNext();
        void onSwipePrev();
    }

    private OnSwipeListener swipeListener;

    public void setOnSwipeListener(OnSwipeListener listener) {
        this.swipeListener = listener;
    }

    public ZoomImageView(Context context) {
        this(context, null);
    }

    public ZoomImageView(Context context, AttributeSet attrs) {
        this(context, attrs, 0);
    }

    public ZoomImageView(Context context, AttributeSet attrs, int defStyleAttr) {
        super(context, attrs, defStyleAttr);
        setScaleType(ScaleType.MATRIX);

        scaleDetector = new ScaleGestureDetector(context, new ScaleGestureDetector.SimpleOnScaleGestureListener() {
            @Override
            public boolean onScale(ScaleGestureDetector detector) {
                float factor = detector.getScaleFactor();
                float targetZoom = currentZoom * factor;
                if (targetZoom < MIN_SCALE) {
                    factor = MIN_SCALE / currentZoom;
                    currentZoom = MIN_SCALE;
                } else if (targetZoom > MAX_SCALE) {
                    factor = MAX_SCALE / currentZoom;
                    currentZoom = MAX_SCALE;
                } else {
                    currentZoom = targetZoom;
                }
                drawMatrix.postScale(factor, factor, detector.getFocusX(), detector.getFocusY());
                fixTranslation();
                setImageMatrix(drawMatrix);
                return true;
            }
        });

        gestureDetector = new GestureDetector(context, new GestureDetector.SimpleOnGestureListener() {
            @Override
            public boolean onDoubleTap(MotionEvent e) {
                if (currentZoom > 1.2f) {
                    resetToFit();
                } else {
                    float factor = MID_SCALE / currentZoom;
                    currentZoom = MID_SCALE;
                    drawMatrix.postScale(factor, factor, e.getX(), e.getY());
                    fixTranslation();
                    setImageMatrix(drawMatrix);
                }
                return true;
            }

            @Override
            public boolean onFling(MotionEvent e1, MotionEvent e2, float velocityX, float velocityY) {
                if (swipeListener == null || currentZoom > 1.05f || e1 == null || e2 == null) {
                    return false;
                }
                float dx = e2.getX() - e1.getX();
                float dy = e2.getY() - e1.getY();
                if (Math.abs(dx) > Math.abs(dy) * 1.4f
                        && Math.abs(dx) > 120f
                        && Math.abs(velocityX) > 350f) {
                    if (dx < 0) {
                        swipeListener.onSwipeNext();
                    } else {
                        swipeListener.onSwipePrev();
                    }
                    return true;
                }
                return false;
            }
        });
    }

    @Override
    protected void onLayout(boolean changed, int left, int top, int right, int bottom) {
        super.onLayout(changed, left, top, right, bottom);
        if (changed) {
            resetToFit();
        }
    }

    @Override
    public void setImageDrawable(Drawable drawable) {
        super.setImageDrawable(drawable);
        resetToFit();
    }

    public void resetToFit() {
        Drawable d = getDrawable();
        int viewW = getWidth();
        int viewH = getHeight();
        if (d == null || viewW <= 0 || viewH <= 0) return;

        int dw = d.getIntrinsicWidth();
        int dh = d.getIntrinsicHeight();
        if (dw <= 0 || dh <= 0) return;

        float scaleX = (float) viewW / dw;
        float scaleY = (float) viewH / dh;
        baseScale = Math.min(scaleX, scaleY);
        currentZoom = MIN_SCALE;

        float dx = (viewW - dw * baseScale) * 0.5f;
        float dy = (viewH - dh * baseScale) * 0.5f;
        drawMatrix.reset();
        drawMatrix.postScale(baseScale, baseScale);
        drawMatrix.postTranslate(dx, dy);
        setImageMatrix(drawMatrix);
    }

    @Override
    public boolean onTouchEvent(MotionEvent event) {
        gestureDetector.onTouchEvent(event);
        scaleDetector.onTouchEvent(event);

        switch (event.getActionMasked()) {
            case MotionEvent.ACTION_DOWN:
                lastTouch.set(event.getX(), event.getY());
                dragging = true;
                break;
            case MotionEvent.ACTION_MOVE:
                if (dragging && !scaleDetector.isInProgress() && currentZoom > 1.01f) {
                    float dx = event.getX() - lastTouch.x;
                    float dy = event.getY() - lastTouch.y;
                    drawMatrix.postTranslate(dx, dy);
                    fixTranslation();
                    setImageMatrix(drawMatrix);
                    lastTouch.set(event.getX(), event.getY());
                }
                break;
            case MotionEvent.ACTION_UP:
            case MotionEvent.ACTION_CANCEL:
                dragging = false;
                break;
            default:
                break;
        }
        return true;
    }

    private void fixTranslation() {
        Drawable d = getDrawable();
        if (d == null) return;
        drawMatrix.getValues(matrixValues);
        float transX = matrixValues[Matrix.MTRANS_X];
        float transY = matrixValues[Matrix.MTRANS_Y];
        float scale = matrixValues[Matrix.MSCALE_X];

        float contentW = d.getIntrinsicWidth() * scale;
        float contentH = d.getIntrinsicHeight() * scale;
        int viewW = getWidth();
        int viewH = getHeight();

        float fixX = computeFixDelta(transX, viewW, contentW);
        float fixY = computeFixDelta(transY, viewH, contentH);
        if (fixX != 0f || fixY != 0f) {
            drawMatrix.postTranslate(fixX, fixY);
        }
    }

    private static float computeFixDelta(float trans, float viewSize, float contentSize) {
        if (contentSize <= viewSize) {
            float centered = (viewSize - contentSize) * 0.5f;
            return centered - trans;
        }
        float minTrans = viewSize - contentSize;
        if (trans < minTrans) return minTrans - trans;
        if (trans > 0f) return -trans;
        return 0f;
    }
}
