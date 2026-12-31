package com.mya1.transfer.ui;

import android.content.Context;
import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.text.Normalizer;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.zip.GZIPInputStream;

/**
 * Exact Java implementation of OpenAI CLIP SimpleTokenizer (byte-level BPE, context length 77).
 * Matches clip.tokenize() token-for-token so dynamic text prompts can be encoded directly on Android.
 */
final class ClipBpe {
    static final int CONTEXT_LENGTH = 77;
    static final int MAX_PROMPTS = 16;
    private static final int MERGE_COUNT = 49152 - 256 - 2; // 48894

    private static final Pattern PAT = Pattern.compile(
            "<\\|startoftext\\|>|<\\|endoftext\\|>|'s|'t|'re|'ve|'m|'ll|'d|[a-z]+|[0-9]|[^\\sa-z0-9]+");

    private final String[] byteEncoder = new String[256];
    private final Map<String, Integer> encoder = new HashMap<>(65536);
    private final Map<String, Integer> bpeRanks = new HashMap<>(65536);
    private final ConcurrentHashMap<String, String> cache = new ConcurrentHashMap<>();
    final int sotTokenId;
    final int eotTokenId;

    static ClipBpe fromAssets(Context context) throws IOException {
        try (InputStream raw = context.getAssets().open("clip_bpe.bin");
             InputStream gz = new GZIPInputStream(raw)) {
            return new ClipBpe(gz);
        }
    }

    ClipBpe(InputStream plainVocabStream) throws IOException {
        List<Integer> bs = new ArrayList<>(256);
        for (int b = '!'; b <= '~'; b++) bs.add(b);
        for (int b = 0xA1; b <= 0xAC; b++) bs.add(b);
        for (int b = 0xAE; b <= 0xFF; b++) bs.add(b);
        List<Integer> cs = new ArrayList<>(bs);
        int n = 0;
        for (int b = 0; b < 256; b++) {
            if (!bs.contains(b)) {
                bs.add(b);
                cs.add(256 + n);
                n++;
            }
        }
        List<String> vocab = new ArrayList<>(50000);
        for (int i = 0; i < 256; i++) {
            String s = String.valueOf((char) cs.get(i).intValue());
            byteEncoder[bs.get(i)] = s;
            vocab.add(s);
        }
        for (int i = 0; i < 256; i++) {
            vocab.add(vocab.get(i) + "</w>");
        }

        try (BufferedReader br = new BufferedReader(new InputStreamReader(plainVocabStream, StandardCharsets.UTF_8))) {
            br.readLine(); // skip header line
            int rank = 0;
            String line;
            while (rank < MERGE_COUNT && (line = br.readLine()) != null) {
                int sp = line.indexOf(' ');
                if (sp <= 0) continue;
                String a = line.substring(0, sp);
                String b = line.substring(sp + 1);
                bpeRanks.put(a + "\0" + b, rank++);
                vocab.add(a + b);
            }
        }
        vocab.add("<|startoftext|>");
        vocab.add("<|endoftext|>");
        for (int i = 0; i < vocab.size(); i++) {
            encoder.put(vocab.get(i), i);
        }
        sotTokenId = encoder.get("<|startoftext|>");
        eotTokenId = encoder.get("<|endoftext|>");
        cache.put("<|startoftext|>", "<|startoftext|>");
        cache.put("<|endoftext|>", "<|endoftext|>");
    }

    int[] tokenize(String text) {
        int[] out = new int[CONTEXT_LENGTH];
        List<Integer> ids = encode(text == null ? "" : text);
        out[0] = sotTokenId;
        int len = Math.min(ids.size(), CONTEXT_LENGTH - 2);
        for (int i = 0; i < len; i++) {
            out[1 + i] = ids.get(i);
        }
        out[1 + len] = eotTokenId;
        return out;
    }

    List<Integer> encode(String raw) {
        String text = cleanText(raw).toLowerCase(Locale.ROOT);
        StringBuilder kinds = new StringBuilder(text.length());
        for (int i = 0; i < text.length(); i++) {
            char c = text.charAt(i);
            if (c < 128 || Character.isWhitespace(c)) {
                kinds.append(c);
            } else {
                int type = Character.getType(c);
                if (type == Character.UPPERCASE_LETTER || type == Character.LOWERCASE_LETTER
                        || type == Character.TITLECASE_LETTER || type == Character.MODIFIER_LETTER
                        || type == Character.OTHER_LETTER) {
                    kinds.append('z');
                } else if (type == Character.DECIMAL_DIGIT_NUMBER || type == Character.LETTER_NUMBER
                        || type == Character.OTHER_NUMBER) {
                    kinds.append('0');
                } else {
                    kinds.append('!');
                }
            }
        }

        List<Integer> result = new ArrayList<>();
        Matcher m = PAT.matcher(kinds);
        while (m.find()) {
            String piece = text.substring(m.start(), m.end());
            byte[] utf8 = piece.getBytes(StandardCharsets.UTF_8);
            StringBuilder mapped = new StringBuilder(utf8.length);
            for (byte b : utf8) {
                mapped.append(byteEncoder[b & 0xFF]);
            }
            String bped = bpe(mapped.toString());
            for (String tok : bped.split(" ")) {
                Integer id = encoder.get(tok);
                if (id != null) result.add(id);
            }
        }
        return result;
    }

    private String bpe(String token) {
        String cached = cache.get(token);
        if (cached != null) return cached;
        if (token.isEmpty()) return "";

        List<String> word = new ArrayList<>(token.length());
        for (int i = 0; i < token.length() - 1; i++) {
            word.add(token.substring(i, i + 1));
        }
        word.add(token.substring(token.length() - 1) + "</w>");

        if (word.size() == 1) {
            cache.put(token, word.get(0));
            return word.get(0);
        }

        while (word.size() > 1) {
            String bestFirst = null;
            String bestSecond = null;
            int bestRank = Integer.MAX_VALUE;
            for (int i = 0; i < word.size() - 1; i++) {
                String a = word.get(i);
                String b = word.get(i + 1);
                Integer r = bpeRanks.get(a + "\0" + b);
                if (r != null && r < bestRank) {
                    bestRank = r;
                    bestFirst = a;
                    bestSecond = b;
                }
            }
            if (bestFirst == null) break;

            List<String> next = new ArrayList<>(word.size());
            int i = 0;
            while (i < word.size()) {
                if (i < word.size() - 1 && word.get(i).equals(bestFirst) && word.get(i + 1).equals(bestSecond)) {
                    next.add(bestFirst + bestSecond);
                    i += 2;
                } else {
                    next.add(word.get(i));
                    i += 1;
                }
            }
            word = next;
        }

        String joined = String.join(" ", word);
        cache.put(token, joined);
        return joined;
    }

    private static String cleanText(String s) {
        StringBuilder sb = new StringBuilder(s.length());
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == '\u02BC' || c == '\u2018' || c == '\u2019' || c == '\u201A' || c == '\u201B') {
                sb.append('\'');
            } else if (c == '\u201C' || c == '\u201D' || c == '\u201E' || c == '\u201F') {
                sb.append('"');
            } else if (c == '\u3000' || (c >= '\uFF01' && c <= '\uFFEF')) {
                sb.append(Normalizer.normalize(String.valueOf(c), Normalizer.Form.NFKC));
            } else {
                sb.append(c);
            }
        }
        String nfc = Normalizer.normalize(sb.toString(), Normalizer.Form.NFC);
        return nfc.replaceAll("\\s+", " ").trim();
    }

    static List<String> parsePrompts(String raw) {
        if (raw == null) return List.of();
        Set<String> unique = new LinkedHashSet<>();
        for (String part : raw.split("[,，;；\\r\\n]+")) {
            String trimmed = part.trim();
            if (!trimmed.isEmpty()) {
                unique.add(trimmed);
                if (unique.size() >= MAX_PROMPTS) break;
            }
        }
        return new ArrayList<>(unique);
    }
}
