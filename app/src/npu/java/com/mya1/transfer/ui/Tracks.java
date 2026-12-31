package com.mya1.transfer.ui;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;

/** One instance per stream. All coordinates are normalized to the original frame. */
final class Tracks {
    record Box(int label, float score, float x, float y, float w, float h) {
        float iou(Box b) {
            float dx = Math.min(x+w/2, b.x+b.w/2) - Math.max(x-w/2, b.x-b.w/2);
            float dy = Math.min(y+h/2, b.y+b.h/2) - Math.max(y-h/2, b.y-b.h/2);
            float area = Math.max(0, dx) * Math.max(0, dy);
            return area / (w*h + b.w*b.h - area);
        }
    }

    // Native filter emits [class, score, cx, cy, w, h] in padded input pixels.
    static List<Box> decode(java.nio.FloatBuffer data, int count, float width, float height) {
        return decode(data,count,width,height,640,448);
    }

    // Negative padding maps a center crop back into full preview coordinates.
    static List<Box> decode(java.nio.FloatBuffer data, int count, float width, float height,
                            int inputWidth, int inputHeight) {
        List<Box> boxes = new ArrayList<>();
        float px = (inputWidth-width)/2, py = (inputHeight-height)/2;
        for (int i=0; i<count*6; i+=6) {
            int label = (int)data.get(i);
            float score = data.get(i+1);
            float x = data.get(i+2)-px, y = data.get(i+3)-py;
            float w = data.get(i+4), h = data.get(i+5);
            float l = Math.max(0, (x-w/2)/width), r = Math.min(1, (x+w/2)/width);
            float t = Math.max(0, (y-h/2)/height), b = Math.min(1, (y+h/2)/height);
            if (r>l && b>t) boxes.add(new Box(label, score, (l+r)/2, (t+b)/2, r-l, b-t));
        }
        boxes.sort(Comparator.comparingDouble(Box::score).reversed());
        List<Box> keep = new ArrayList<>();
        outer: for (Box b : boxes) {
            for (Box k : keep) if (k.label == b.label && k.iou(b) > .5f) continue outer;
            keep.add(b);
            if (keep.size() == 64) break;
        }
        return keep;
    }

    record Mark(int id, Box box, List<Box> trail) {}
    private static final class Track {
        int id;
        long seen;
        long matchedFrame;
        Box last, predicted;
        float vx, vy;
        final List<Box> trail = new ArrayList<>();
    }
    private final List<Track> active = new ArrayList<>();
    private final float startGate;
    private int nextId = 1;
    private long frame;

    Tracks() { this(.4f); }
    Tracks(float startGate) { this.startGate = startGate; }

    void reset() {
        active.clear();
        nextId = 1;
        frame = 0;
    }

    // Detections arrive in descending confidence. Weak boxes can maintain an ID only.
    List<Mark> update(List<Box> boxes, long ms) {
        active.removeIf(t -> ms-t.seen > 400 || ms < t.seen);
        List<Mark> marks = new ArrayList<>(boxes.size());
        if (boxes.isEmpty()) return marks;
        // One prediction per track, independent of the number of nearby candidates.
        for (Track t : active) {
            Box a = t.last;
            float dt = Math.min(200, ms-t.seen);
            t.predicted = new Box(a.label, a.score, a.x+t.vx*dt, a.y+t.vy*dt, a.w, a.h);
        }
        frame++;
        for (Box b : boxes) {
            Track match = null;
            double best = .20;
            for (Track t : active) {
                if (t.matchedFrame == frame || t.last.label != b.label) continue;
                Box p = t.predicted;
                double dist = Math.hypot((p.x-b.x)/Math.max(.035f,p.w), (p.y-b.y)/Math.max(.035f,p.h));
                double similarity = p.iou(b) + .45 * Math.max(0, 1-dist/1.6);
                if (similarity > best) { match = t; best = similarity; }
            }
            if (match == null) {
                if (b.score < startGate || active.size() >= 128) continue;
                match = new Track();
                match.id = nextId++;
                active.add(match);
            } else if (ms > match.seen) {
                match.vx = .4f*match.vx + .6f*(b.x-match.last.x)/(ms-match.seen);
                match.vy = .4f*match.vy + .6f*(b.y-match.last.y)/(ms-match.seen);
            }
            match.matchedFrame = frame;
            match.last = b;
            match.seen = ms;
            match.trail.add(b);
            if (match.trail.size()>16) match.trail.remove(0);
            marks.add(new Mark(match.id, b, new ArrayList<>(match.trail)));
        }
        return marks;
    }
}
