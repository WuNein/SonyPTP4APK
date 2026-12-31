package com.mya1.transfer.ui;

import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * Curated Chinese-English vocabulary verified for high recall on YOLOE-26s (Objects365 / LVIS aligned).
 * Users pick Chinese labels directly while the exact highest-scoring English prompt is fed to MobileCLIP2-B.
 */
final class YoloeVocab {
    record Entry(String zh, String en) {}
    record Group(String title, List<Entry> entries) {}
    record Preset(String title, List<String> prompts) {}

    static final List<Group> GROUPS = List.of(
        new Group("赛车与交通", List.of(
            new Entry("汽车/赛车", "car"),
            new Entry("头盔", "helmet"),
            new Entry("摩托车", "motorcycle"),
            new Entry("车轮", "wheel"),
            new Entry("旗帜/赛旗", "flag"),
            new Entry("交通标志", "traffic sign"),
            new Entry("红绿灯", "traffic light"),
            new Entry("公交车", "bus"),
            new Entry("卡车", "truck"),
            new Entry("皮卡", "pickup truck"),
            new Entry("厢式车", "van"),
            new Entry("自行车", "bicycle"),
            new Entry("火车", "train"),
            new Entry("飞机", "airplane"),
            new Entry("直升机", "helicopter"),
            new Entry("船", "boat")
        )),
        new Group("人物与穿搭细节", List.of(
            new Entry("人", "person"),
            new Entry("头部", "head"),
            new Entry("眼镜", "glasses"),
            new Entry("帽子", "hat"),
            new Entry("运动鞋", "sneakers"),
            new Entry("皮鞋", "leather shoes"),
            new Entry("靴子", "boots"),
            new Entry("手表", "watch"),
            new Entry("领带", "tie"),
            new Entry("腰带", "belt"),
            new Entry("手套", "gloves"),
            new Entry("背包", "backpack"),
            new Entry("手提包", "handbag"),
            new Entry("雨伞", "umbrella")
        )),
        new Group("动物与飞鸟", List.of(
            new Entry("鸟", "bird"),
            new Entry("猫", "cat"),
            new Entry("狗", "dog"),
            new Entry("马", "horse"),
            new Entry("羊", "sheep"),
            new Entry("大象", "elephant"),
            new Entry("斑马", "zebra"),
            new Entry("长颈鹿", "giraffe"),
            new Entry("猴子", "monkey"),
            new Entry("熊", "bear")
        )),
        new Group("运动与日常", List.of(
            new Entry("足球", "soccer"),
            new Entry("滑板", "skateboard"),
            new Entry("滑雪板", "skis"),
            new Entry("单板滑雪", "snowboard"),
            new Entry("冲浪板", "surfboard"),
            new Entry("风筝", "kite"),
            new Entry("手机", "cell phone"),
            new Entry("瓶子", "bottle"),
            new Entry("杯子", "cup"),
            new Entry("时钟", "clock")
        ))
    );

    static final List<Preset> PRESETS = List.of(
        new Preset("赛车", List.of("car", "helmet", "motorcycle", "wheel", "flag", "person")),
        new Preset("街拍", List.of("bus", "person", "head", "glasses", "hat", "sneakers", "leather shoes", "watch")),
        new Preset("动物", List.of("bird", "cat", "dog", "horse", "elephant", "zebra", "giraffe", "monkey")),
        new Preset("航空/交通", List.of("airplane", "helicopter", "car", "bus", "truck", "train", "boat", "motorcycle"))
    );

    private static final Map<String, String> EN_TO_ZH;
    static {
        Map<String, String> map = new LinkedHashMap<>();
        for (Group g : GROUPS) {
            for (Entry e : g.entries()) {
                map.put(e.en().toLowerCase(Locale.ROOT), e.zh());
            }
        }
        EN_TO_ZH = Collections.unmodifiableMap(map);
    }

    static boolean isKnown(String en) {
        return en != null && EN_TO_ZH.containsKey(en.trim().toLowerCase(Locale.ROOT));
    }

    static String displayLabel(String en) {
        if (en == null) return "";
        String zh = EN_TO_ZH.get(en.trim().toLowerCase(Locale.ROOT));
        return zh != null ? zh : en;
    }

    static String summarize(List<String> prompts) {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < prompts.size(); i++) {
            if (i > 0) sb.append("、");
            sb.append(displayLabel(prompts.get(i)));
            if (sb.length() > 24 && i < prompts.size() - 1) {
                sb.append("…");
                break;
            }
        }
        return sb.toString();
    }

    private YoloeVocab() {}
}
