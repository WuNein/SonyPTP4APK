package com.mya1.transfer.ui;

import java.io.FileInputStream;
import java.io.InputStream;
import java.util.List;
import java.util.zip.GZIPInputStream;
import org.junit.Test;
import static org.junit.Assert.*;

public class ClipBpeTest {
    private ClipBpe loadTokenizer() throws Exception {
        try (InputStream raw = new FileInputStream("src/yoloe/assets/clip_bpe.bin");
             InputStream gz = new GZIPInputStream(raw)) {
            return new ClipBpe(gz);
        }
    }

    private void assertTokens(ClipBpe tok, String text, int... expectedPrefix) {
        int[] got = tok.tokenize(text);
        assertEquals(77, got.length);
        for (int i = 0; i < expectedPrefix.length; i++) {
            assertEquals("Mismatch at pos " + i + " for '" + text + "'", expectedPrefix[i], got[i]);
        }
        for (int i = expectedPrefix.length; i < 77; i++) {
            assertEquals("Expected zero padding at pos " + i, 0, got[i]);
        }
    }

    @Test
    public void matchesOpenAiClipTokensExactly() throws Exception {
        ClipBpe tok = loadTokenizer();
        assertTokens(tok, "bus", 49406, 2840, 49407);
        assertTokens(tok, "race car", 49406, 2471, 1615, 49407);
        assertTokens(tok, "helmet", 49406, 11122, 49407);
        assertTokens(tok, "headlight", 49406, 1603, 1395, 49407);
        assertTokens(tok, "red Ferrari 488 GT3", 49406, 736, 9606, 275, 279, 279, 4725, 274, 49407);
        assertTokens(tok, "driver's helmet", 49406, 4383, 568, 11122, 49407);
        assertTokens(tok, "rear wing", 49406, 10223, 1340, 49407);
        assertTokens(tok, "person", 49406, 2533, 49407);
    }

    @Test
    public void parsesCommaAndChineseCommaPromptsUpTo16() {
        List<String> list = ClipBpe.parsePrompts("race car， helmet, headlight; wheel\n person, helmet");
        assertEquals(List.of("race car", "helmet", "headlight", "wheel", "person"), list);
    }

    @Test
    public void vocabMapsVerifiedEnglishPromptsToChinese() {
        assertEquals("汽车/赛车", YoloeVocab.displayLabel("car"));
        assertEquals("运动鞋", YoloeVocab.displayLabel("sneakers"));
        assertEquals("眼镜", YoloeVocab.displayLabel("glasses"));
        assertEquals("头盔", YoloeVocab.displayLabel("helmet"));
        assertEquals("custom thing", YoloeVocab.displayLabel("custom thing"));
    }
}
