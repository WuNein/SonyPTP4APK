package com.mya1.transfer.ui;

import android.content.Context;
import android.graphics.*;
import android.view.View;

final class TrackView extends View {
    private final Paint pen = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint searchPen = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint maskPaint = new Paint(Paint.FILTER_BITMAP_FLAG);
    private final RectF maskRect = new RectF();
    private final float dp = getResources().getDisplayMetrics().density;
    private Yolo26.Result result;
    private Bitmap maskOverlay;
    private int selected;
    private Tracks.Box searchBox;
    private boolean hasFilterPoint;
    private float filterX, filterY;
    void select(int id) { selected=id; if (id!=0) searchBox=null; else hasFilterPoint=false; invalidate(); }
    void searching(Tracks.Box box) { searchBox=box; if (box!=null) { selected=0; hasFilterPoint=false; } invalidate(); }
    void filterPoint(float x, float y) { filterX=x; filterY=y; hasFilterPoint=true; invalidate(); }
    void mask(Bitmap bmp) { maskOverlay = bmp; invalidate(); }
    private static final String[] LABELS = ("人 自行车 汽车 摩托车 飞机 公交车 火车 卡车 船 交通灯 消防栓 停车标志 停车计时器 长椅 鸟 猫 狗 马 羊 牛 大象 熊 斑马 长颈鹿 " +
            "背包 伞 手袋 领带 行李箱 飞盘 滑雪板 单板滑雪 球 风筝 棒球棒 棒球手套 滑板 冲浪板 网球拍 瓶子 酒杯 杯子 叉子 刀 勺子 碗 香蕉 苹果 三明治 橙子 西兰花 胡萝卜 热狗 披萨 甜甜圈 蛋糕 " +
            "椅子 沙发 盆栽 床 餐桌 马桶 电视 笔记本 鼠标 遥控器 键盘 手机 微波炉 烤箱 烤面包机 水槽 冰箱 书 钟 花瓶 剪刀 玩具熊 吹风机 牙刷").split(" ");

    TrackView(Context context) {
        super(context);
        searchPen.setStyle(Paint.Style.STROKE);
        searchPen.setColor(0xFFFFC107);
        searchPen.setStrokeWidth(3*dp);
        searchPen.setPathEffect(new DashPathEffect(new float[]{10*dp, 6*dp}, 0));
    }
    void show(Yolo26.Result r) { result = r; invalidate(); }

    @Override protected void onDraw(Canvas c) {
        if (result == null) return;
        float s = Math.min((float)getWidth()/result.width(), (float)getHeight()/result.height());
        float w = s*result.width(), h = s*result.height();
        c.translate((getWidth()-w)/2,(getHeight()-h)/2);
        if (maskOverlay != null && !maskOverlay.isRecycled()) {
            maskRect.set(0f, 0f, w, h);
            c.drawBitmap(maskOverlay, null, maskRect, maskPaint);
        }
        pen.setStrokeWidth(2*dp);
        pen.setTextSize(13*dp);
        for (Tracks.Mark mark : result.marks()) {
            Tracks.Box b = mark.box();
            float x = w*(b.x()-b.w()/2), y = h*(b.y()-b.h()/2);
            pen.setColor(Color.HSVToColor(new float[]{(mark.id()*137)%360,.72f,1}));
            pen.setStrokeWidth((mark.id()==selected ? 4 : 2)*dp);
            if (mark.id()==selected) pen.setColor(Color.GREEN);
            pen.setStyle(Paint.Style.STROKE);
            c.drawRect(x,y,x+w*b.w(),y+h*b.h(),pen);
            Tracks.Box prev = null;
            for (Tracks.Box p : mark.trail()) {
                if (prev!=null) c.drawLine(prev.x()*w,prev.y()*h,p.x()*w,p.y()*h,pen);
                prev = p;
            }
            String[] custom = result.labels();
            String name = (custom != null && b.label() >= 0 && b.label() < custom.length)
                    ? YoloeVocab.displayLabel(custom[b.label()])
                    : (b.label() >= 0 && b.label() < LABELS.length ? LABELS[b.label()] : ("cls" + b.label()));
            String label = "#"+mark.id()+" "+name+" "+Math.round(b.score()*100)+"%";
            float tw = pen.measureText(label)+8*dp;
            x = Math.max(0,Math.min(x,w-tw));
            y = Math.max(y,20*dp);
            pen.setStyle(Paint.Style.FILL);
            c.drawRect(x,y-20*dp,x+tw,y,pen);
            pen.setColor(Color.BLACK);
            c.drawText(label,x+4*dp,y-5*dp,pen);
        }
        if (searchBox != null) {
            float sx = w*(searchBox.x()-searchBox.w()/2);
            float sy = h*(searchBox.y()-searchBox.h()/2);
            float sw = w*searchBox.w(), sh = h*searchBox.h();
            c.drawRect(sx, sy, sx+sw, sy+sh, searchPen);
            String tag = "搜寻目标…";
            float tw = pen.measureText(tag)+8*dp;
            float tx = Math.max(0, Math.min(sx, w-tw));
            float ty = Math.max(sy, 20*dp);
            pen.setStyle(Paint.Style.FILL);
            pen.setColor(0xCCFFC107);
            c.drawRect(tx, ty-20*dp, tx+tw, ty, pen);
            pen.setColor(Color.BLACK);
            c.drawText(tag, tx+4*dp, ty-5*dp, pen);
        }
        if (hasFilterPoint && selected != 0) {
            float fx = w * filterX, fy = h * filterY;
            pen.setStyle(Paint.Style.FILL);
            pen.setColor(0xEE00E5FF);
            c.drawCircle(fx, fy, 4*dp, pen);
            pen.setStyle(Paint.Style.STROKE);
            pen.setStrokeWidth(1.5f*dp);
            pen.setColor(Color.WHITE);
            c.drawCircle(fx, fy, 4.5f*dp, pen);
        }
    }
}
