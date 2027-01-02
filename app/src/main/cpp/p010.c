#include <android/bitmap.h>
#include <arm_neon.h>
#include <jni.h>
#include <stdint.h>

// Same full-range BT.709 coefficients, rounding and top-left chroma as
// fillYuvFromPackedIntTile. P010 stores each ten-bit code in bits 15..6.
static inline uint16x4_t chroma(uint32x4_t c, uint32x4_t y, int scale) {
    int32x4_t delta = vreinterpretq_s32_u32(vsubq_u32(c, y));
    int32x4_t code = vaddq_s32(vdupq_n_s32(512), vshrq_n_s32(vmulq_n_s32(delta, scale), 10));
    return vshl_n_u16(vmin_u16(vqmovun_s32(code), vdup_n_u16(1023)), 6);
}

// The decoder returns nine tightly packed 2880x1920 P010 pictures.
// Match the system full-range 601 -> RGBA_1010102 rounding before 709 encoding.
// Four adjacent luma pixels share two pairs of upper-eight-bit chroma samples.
static inline uint32x4_t grid_pixels(const uint16_t *tile, unsigned x, unsigned yoff) {
    uint16x4_t y = vshr_n_u16(vld1_u16(tile + yoff * 2880 + x), 6);
    uint16x4_t uv = vshr_n_u16(vld1_u16(tile + 2880*1920 + (yoff/2)*2880 + x), 8);
    int16x4_t c = vreinterpret_s16_u16(vsub_u16(uv, vdup_n_u16(128)));
    int16x4_t u = vtrn1_s16(c, c), v = vtrn2_s16(c, c);
    int16x4_t base = vreinterpret_s16_u16(vadd_u16(vshrn_n_u32(vmull_n_u16(y, 255), 4),
                                                  vdup_n_u16(32)));
    int16x4_t r = vmla_n_s16(base, v, 90);
    int16x4_t g = vmls_n_s16(vmls_n_s16(base, u, 22), v, 46);
    int16x4_t b = vmla_n_s16(base, u, 113);
    int16x4_t zero = vdup_n_s16(0), max = vdup_n_s16(1023);
    uint16x4_t rr = vreinterpret_u16_s16(vmax_s16(zero, vmin_s16(max, vshr_n_s16(r, 4))));
    uint16x4_t gg = vreinterpret_u16_s16(vmax_s16(zero, vmin_s16(max, vshr_n_s16(g, 4))));
    uint16x4_t bb = vreinterpret_u16_s16(vmax_s16(zero, vmin_s16(max, vshr_n_s16(b, 4))));
    return vorrq_u32(vmovl_u16(rr), vorrq_u32(vshll_n_u16(gg, 10),
                                              vshlq_n_u32(vmovl_u16(bb), 20)));
}

JNIEXPORT jboolean JNICALL
Java_com_mya1_transfer_export_Heic10BitTranscoder_convertP010(
        JNIEnv *env, jclass cls, jobject bitmap, jobject grid, jint left, jint top,
        jobject yPlane, jobject uPlane, jobject vPlane, jint ys, jint cs) {
    AndroidBitmapInfo info;
    const uint16_t *planes = NULL;
    if (grid) {
        planes = (*env)->GetDirectBufferAddress(env, grid);
        if (!planes || (*env)->GetDirectBufferCapacity(env, grid) != 8640*5760*3 ||
            left < 0 || top < 0 || left >= 8640 || top >= 5760 || (left % 4)) return JNI_FALSE;
        info.width = 8640;
        info.height = 5760;
    } else if (AndroidBitmap_getInfo(env, bitmap, &info) != 0 ||
        info.format != ANDROID_BITMAP_FORMAT_RGBA_1010102 || left < 0 || top < 0 ||
        (uint32_t)left >= info.width || (uint32_t)top >= info.height ||
        info.stride < (uint64_t)info.width * 4 || info.stride % 4 ||
        ys < 1024 || cs < 1024 || (ys | cs) & 1) return JNI_FALSE;

    uint8_t *yp = (*env)->GetDirectBufferAddress(env, yPlane);
    uint8_t *up = (*env)->GetDirectBufferAddress(env, uPlane);
    uint8_t *vp = (*env)->GetDirectBufferAddress(env, vPlane);
    if (!yp || !up || !vp || vp != up + 2 ||
        (*env)->GetDirectBufferCapacity(env, yPlane) < 511LL * ys + 1024 ||
        (*env)->GetDirectBufferCapacity(env, uPlane) < 255LL * cs + 1022 ||
        (*env)->GetDirectBufferCapacity(env, vPlane) < 255LL * cs + 1022) return JNI_FALSE;

    void *pixels;
    if (!grid && AndroidBitmap_lockPixels(env, bitmap, &pixels) != 0) return JNI_FALSE;
    unsigned width = info.width - left;
    unsigned height = info.height - top;
    const uint32x4_t mask = vdupq_n_u32(1023);
    for (unsigned row = 0; row < 512; ++row) {
        unsigned sy = top + (row < height ? row : height - 1);
        const uint32_t *src = grid ? NULL : (const uint32_t *)((uint8_t *)pixels + (size_t)sy * info.stride) + left;
        uint16_t *luma = (uint16_t *)(yp + (size_t)row * ys);
        uint16_t *uv = (uint16_t *)(up + (size_t)(row / 2) * cs);
        for (unsigned x = 0; x < 512; x += 4) {
            uint32x4_t px;
            if (planes) {
                unsigned sx = left + (x < width ? x : width - 4);
                unsigned tile = (sy / 1920) * 3 + sx / 2880;
                px = grid_pixels(planes + tile * (2880*1920*3/2), sx % 2880, sy % 1920);
                if (x >= width) px = vdupq_laneq_u32(px, 3);
            } else if (x + 4 <= width) {
                px = vld1q_u32(src + x);
            } else {
                uint32_t edge[4];
                for (unsigned i = 0; i < 4; ++i) edge[i] = src[x+i < width ? x+i : width-1];
                px = vld1q_u32(edge);
            }
            uint32x4_t r = vandq_u32(px, mask);
            uint32x4_t g = vandq_u32(vshrq_n_u32(px, 10), mask);
            uint32x4_t b = vandq_u32(vshrq_n_u32(px, 20), mask);
            uint32x4_t sum = vmlaq_n_u32(vmlaq_n_u32(vmulq_n_u32(r, 218), g, 732), b, 74);
            uint32x4_t y = vrshrq_n_u32(sum, 10);
            vst1_u16(luma + x, vshl_n_u16(vmovn_u32(y), 6));
            if (!(row & 1)) {
                uint16x4_t u = chroma(b, y, 552);
                uint16x4_t v = chroma(r, y, 650);
                // Interleave samples 0 and 2 into U0 V0 U2 V2.
                vst1_u16(uv + x, vzip1_u16(vuzp1_u16(u, u), vuzp1_u16(v, v)));
            }
        }
    }
    if (!grid) AndroidBitmap_unlockPixels(env, bitmap);
    return JNI_TRUE;
}

static inline uint8_t clamp_u8(int v) {
    return (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v));
}

// Fast ARM64 NEON full-range BT.601 UYVY (4:2:2 packed) -> RGBA_8888 Bitmap converter.
// Processes 8 pixels (16 UYVY bytes -> 32 RGBA bytes) per vector iteration.
JNIEXPORT jboolean JNICALL
Java_com_mya1_transfer_ptp_TurboYuv_uyvyToBitmapNative(
        JNIEnv *env, jclass cls, jbyteArray uyvyArr, jint offset, jint length,
        jint width, jint height, jint stridePixels, jobject bitmap) {
    (void)cls;
    if (!uyvyArr || !bitmap || width <= 0 || height <= 0 || (width & 1) != 0) return JNI_FALSE;
    int stride = stridePixels >= width ? stridePixels : width;
    int64_t need = (int64_t)height * (int64_t)stride * 2;
    jsize arrLen = (*env)->GetArrayLength(env, uyvyArr);
    if (offset < 0 || length < need || (int64_t)offset + length > arrLen) return JNI_FALSE;

    AndroidBitmapInfo info;
    if (AndroidBitmap_getInfo(env, bitmap, &info) != 0 ||
        info.format != ANDROID_BITMAP_FORMAT_RGBA_8888 ||
        (int)info.width != width || (int)info.height != height) {
        return JNI_FALSE;
    }

    void *dstPixels = NULL;
    if (AndroidBitmap_lockPixels(env, bitmap, &dstPixels) != 0) {
        return JNI_FALSE;
    }
    jbyte *raw = (*env)->GetPrimitiveArrayCritical(env, uyvyArr, NULL);
    if (!raw) {
        AndroidBitmap_unlockPixels(env, bitmap);
        return JNI_FALSE;
    }

    const uint8_t *srcBase = (const uint8_t *)raw + offset;
    uint8_t *dstBase = (uint8_t *)dstPixels;
    const size_t srcRowBytes = (size_t)stride * 2u;
    const size_t dstRowBytes = (size_t)info.stride;
    const int16x8_t v128 = vdupq_n_s16(128);
    const uint8x8_t alpha8 = vdup_n_u8(255);

    for (int row = 0; row < height; ++row) {
        const uint8_t *sp = srcBase + (size_t)row * srcRowBytes;
        uint8_t *dp = dstBase + (size_t)row * dstRowBytes;
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            // 16 bytes = U0 Y0 V0 Y1 U2 Y2 V2 Y3 U4 Y4 V4 Y5 U6 Y6 V6 Y7
            // vld4_u8 -> val[0]={U0,U2,U4,U6}, val[1]={Y0,Y2,Y4,Y6}, val[2]={V0,V2,V4,V6}, val[3]={Y1,Y3,Y5,Y7}
            uint8x8x2_t pairs = vld2_u8(sp + (size_t)x * 2u);
            // pairs.val[0] = {U0, V0, U2, V2, U4, V4, U6, V6}
            // pairs.val[1] = {Y0, Y1, Y2, Y3, Y4, Y5, Y6, Y7}
            uint8x8_t u_dup = vtrn1_u8(pairs.val[0], pairs.val[0]); // {U0,U0,U2,U2,U4,U4,U6,U6}
            uint8x8_t v_dup = vtrn2_u8(pairs.val[0], pairs.val[0]); // {V0,V0,V2,V2,V4,V4,V6,V6}

            int16x8_t y16 = vreinterpretq_s16_u16(vmovl_u8(pairs.val[1]));
            int16x8_t u16 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(u_dup)), v128);
            int16x8_t v16 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(v_dup)), v128);

            // Full-range BT.601 fixed-point (shift 6 -> scale 64):
            // R = Y + (90*V + 32)>>6
            // G = Y - (22*U + 46*V + 32)>>6
            // B = Y + (113*U + 32)>>6
            int16x8_t y64 = vaddq_s16(vshlq_n_s16(y16, 6), vdupq_n_s16(32));
            int16x8_t r64 = vmlaq_n_s16(y64, v16, 90);
            int16x8_t g64 = vmlsq_n_s16(vmlsq_n_s16(y64, u16, 22), v16, 46);
            int16x8_t b64 = vmlaq_n_s16(y64, u16, 113);

            uint8x8x4_t rgba;
            rgba.val[0] = vqmovun_s16(vshrq_n_s16(r64, 6));
            rgba.val[1] = vqmovun_s16(vshrq_n_s16(g64, 6));
            rgba.val[2] = vqmovun_s16(vshrq_n_s16(b64, 6));
            rgba.val[3] = alpha8;
            vst4_u8(dp + (size_t)x * 4u, rgba);
        }
        for (; x < width; x += 2) {
            const uint8_t *p = sp + (size_t)x * 2u;
            int u = (int)p[0] - 128;
            int y0 = (int)p[1];
            int v = (int)p[2] - 128;
            int y1 = (int)p[3];
            int ro = (359 * v + 128) >> 8;
            int go = (88 * u + 183 * v + 128) >> 8;
            int bo = (454 * u + 128) >> 8;
            uint8_t *q = dp + (size_t)x * 4u;
            q[0] = clamp_u8(y0 + ro); q[1] = clamp_u8(y0 - go); q[2] = clamp_u8(y0 + bo); q[3] = 255;
            q[4] = clamp_u8(y1 + ro); q[5] = clamp_u8(y1 - go); q[6] = clamp_u8(y1 + bo); q[7] = 255;
        }
    }

    (*env)->ReleasePrimitiveArrayCritical(env, uyvyArr, raw, JNI_ABORT);
    AndroidBitmap_unlockPixels(env, bitmap);
    return JNI_TRUE;
}
