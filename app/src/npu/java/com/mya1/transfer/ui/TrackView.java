package com.mya1.transfer.ui;

import android.content.Context;
import android.graphics.*;
import android.view.View;

final class TrackView extends View {
    private final Paint pen = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final float dp = getResources().getDisplayMetrics().density;
    private Yolo26.Result result;
    private static final String[] LABELS = ("人 自行车 汽车 摩托车 飞机 公交车 火车 卡车 船 交通灯 消防栓 停车标志 停车计时器 长椅 鸟 猫 狗 马 羊 牛 大象 熊 斑马 长颈鹿 " +
            "背包 伞 手袋 领带 行李箱 飞盘 滑雪板 单板滑雪 球 风筝 棒球棒 棒球手套 滑板 冲浪板 网球拍 瓶子 酒杯 杯子 叉子 刀 勺子 碗 香蕉 苹果 三明治 橙子 西兰花 胡萝卜 热狗 披萨 甜甜圈 蛋糕 " +
            "椅子 沙发 盆栽 床 餐桌 马桶 电视 笔记本 鼠标 遥控器 键盘 手机 微波炉 烤箱 烤面包机 水槽 冰箱 书 钟 花瓶 剪刀 玩具熊 吹风机 牙刷").split(" ");

    TrackView(Context context) { super(context); }
    void show(Yolo26.Result r) { result = r; invalidate(); }

    @Override protected void onDraw(Canvas c) {
        if (result == null) return;
        float s = Math.min((float)getWidth()/result.width(), (float)getHeight()/result.height());
        float w = s*result.width(), h = s*result.height();
        c.translate((getWidth()-w)/2,(getHeight()-h)/2);
        pen.setStrokeWidth(2*dp);
        pen.setTextSize(13*dp);
        for (Tracks.Mark mark : result.marks()) {
            Tracks.Box b = mark.box();
            float x = w*(b.x()-b.w()/2), y = h*(b.y()-b.h()/2);
            pen.setColor(Color.HSVToColor(new float[]{(mark.id()*137)%360,.72f,1}));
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
    }
}
