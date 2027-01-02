package com.mya1.transfer.ui;

/** Predict only sustained motion. Stop, turn and reacquisition measurements own the new point. */
final class SportAim {
    private float lastX, lastY, prevX, prevY, dx, dy;
    private long lastTime, prevTime;
    private boolean havePair;
    float x,y;

    void reset(float mx,float my,long ns) {
        lastX=x=mx;
        lastY=y=my;
        lastTime=ns;
        havePair=false;
    }

    void update(float mx,float my,long ns,float width,float height) {
        update(mx,my,ns,width,height,65_000_000L);
    }

    void update(float mx,float my,long ns,float width,float height,long horizonNs) {
        project(mx,my,ns,width,height,horizonNs,this);
        long dt=ns-lastTime;
        if (dt<=0 || dt>90_000_000L) {
            reset(mx,my,ns);
            return;
        }
        float sx=mx-lastX, sy=my-lastY;
        prevX=lastX; prevY=lastY; prevTime=lastTime;
        lastX=mx; lastY=my; lastTime=ns;
        dx=sx; dy=sy; havePair=true;
    }

    // Preview into a separate output without feeding provisional positions into history.
    void project(float mx,float my,long ns,float width,float height,long horizonNs,SportAim out) {
        float sx=mx-lastX, sy=my-lastY;
        out.x=mx;
        out.y=my;
        if (havePair && ns>lastTime && ns-lastTime<=90_000_000L) {
            // Treat axes separately so vertical mask jitter cannot suppress horizontal motion.
            float scale=(float)horizonNs/(ns-prevTime);
            float lx=lead(sx,dx,mx-prevX,scale);
            float ly=lead(sy,dy,my-prevY,scale);
            float length=(float)Math.hypot(lx,ly);
            float cap=Math.min(.085f, Math.max(.025f,.55f*(float)Math.hypot(width,height)));
            float factor=length>cap ? cap/length : 1f;
            out.x=Math.max(0f,Math.min(1f,mx+lx*factor));
            out.y=Math.max(0f,Math.min(1f,my+ly*factor));
        }
    }

    private static float lead(float step,float prior,float distance,float scale) {
        float speed=Math.abs(step), previous=Math.abs(prior);
        if (speed<.001f) return 0f;
        if (step*prior<=0 || previous<.0006f) {
            // No extrapolation on a reversal at speed. Ease out of a near-stop.
            return previous<.004f && speed>.005f && speed<.04f ? step*.6f : 0f;
        }
        float brake=Math.min(1f,speed/previous);
        return Math.copySign(Math.min(Math.max(2.3f,Math.min(3f,scale*2))*speed,Math.abs(distance)*scale*brake),step);
    }
}
