#define _GNU_SOURCE
#include <sched.h>
#include <android/bitmap.h>
#include <arm_neon.h>
#include <jni.h>
#include <stdint.h>
#include <string.h>

#define MAX_WIDTH 1280
#define MAX_HEIGHT 1280


static inline float32x4_t norm(uint16x4_t pixels) {
    return vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(pixels)), 1.0f/255.0f);
}

// Bilinear sampler. A group of four destinations reads one bounded 16-pixel
// window per source row. Unsupported formats/ratios use the Canvas path.
typedef struct {
    int start;
    uint8x16_t left, right, weight;
} Group;

static inline uint8x16_t blend(uint8x16_t a, uint8x16_t b, uint8x16_t fraction) {
    // a*256 + (b-a)*fraction, with modular intermediates and rounded narrowing.
    uint16x8_t lo = vshll_n_u8(vget_low_u8(a),8);
    uint16x8_t hi = vshll_high_n_u8(a,8);
    lo = vmlsl_u8(lo,vget_low_u8(a),vget_low_u8(fraction));
    hi = vmlsl_high_u8(hi,a,fraction);
    lo = vmlal_u8(lo,vget_low_u8(b),vget_low_u8(fraction));
    hi = vmlal_high_u8(hi,b,fraction);
    return vrshrn_high_n_u16(vrshrn_n_u16(lo,8),hi,8);
}

static inline uint8x16_t horizontal(const uint8_t *row, const Group *g) {
    uint8x16x4_t window = vld1q_u8_x4(row+g->start*4);
    return blend(vqtbl4q_u8(window,g->left),vqtbl4q_u8(window,g->right),g->weight);
}

static inline void normalize_row(float *dest, const uint8_t *row, int width) {
    for (int x=0;x<width;x+=8) {
        uint8x8x4_t p = vld4_u8(row+x*4);
        float32x4x3_t lo,hi;
        for (int c=0;c<3;c++) {
            uint16x8_t u = vmovl_u8(p.val[c]);
            lo.val[c] = norm(vget_low_u16(u));
            hi.val[c] = norm(vget_high_u16(u));
        }
        vst3q_f32(dest,lo);
        vst3q_f32(dest+12,hi);
        dest+=24;
    }
}

#include <pthread.h>
#include <semaphore.h>
#include <errno.h>
#include <stdlib.h>

typedef struct {
    const uint8_t *pixels;
    uint8_t *dest;
    const Group *groups;
    AndroidBitmapInfo info;
    int iw,ih,packed,first,count,last,stride,bytes,h;
    float dy,stepY;
} ResizeJob;

static void rows(const ResizeJob *job,int start,int end) {
    int iw=job->iw,ih=job->ih;
    int packed=job->packed,first=job->first,count=job->count,last=job->last;
    int stride=job->stride,bytes=job->bytes,h=job->h;
    const uint8_t *pixels=job->pixels;
    uint8_t *dest=job->dest+start*stride;
    const Group *groups=job->groups;
    AndroidBitmapInfo info=job->info;
    float dy=job->dy,stepY=job->stepY;
    uint8_t line[4*(MAX_WIDTH+4)];
    for (int y=start;y<end;y++,dest+=stride) {
        if (y+.5f<dy || y+.5f>=ih-dy) {
            if (bytes) memset(dest,114,stride);
            else for (int i=0;i<iw*3;i++) ((float*)dest)[i]=114.f/255.f;
            continue;
        }
        float v=(y+.5f-dy)*stepY-.5f;
        if (v<0) v=0;
        if (v>h-1) v=h-1;
        int top=(int)v, bottom=top<h-1 ? top+1 : top;
        const uint8_t *a=(uint8_t*)pixels+top*info.stride;
        const uint8_t *b=(uint8_t*)pixels+bottom*info.stride;
        uint8x16_t fy=vdupq_n_u8((uint8_t)((v-top)*256));
        uint8_t *row = packed ? dest : line+4*first;
        for (int x=0;x<count;x++) {
            const Group *g=&groups[x];
            vst1q_u8(row+16*x,blend(horizontal(a,g),horizontal(b,g),fy));
        }
        if (packed) continue;
        if (first) {
            memset(line,114,first*4);
            memset(line+last*4,114,first*4);
        }
        if (bytes) {
            for (int x=0;x<iw;x+=16) {
                uint8x16x4_t rgba = vld4q_u8(line+4*x);
                uint8x16x3_t rgb = {{rgba.val[0],rgba.val[1],rgba.val[2]}};
                vst3q_u8(dest+3*x,rgb);
            }
        } else normalize_row((float*)dest,line,iw);
    }
}

// Owned by one Yolo26 instance. Resize and close are serialized on the AI executor.
// The helper borrows pixels and the lookup table until it signals completion.
typedef struct {
    pthread_t thread;
    sem_t begin,done;
    const ResizeJob *job;
} Helper;

static void wait_signal(sem_t *signal) {
    while (sem_wait(signal) == -1 && errno == EINTR) {}
}

static void *resize_worker(void *arg) {
    Helper *helper=arg;
    pthread_setname_np(pthread_self(),"MyA1-resize");
    for (;;) {
        wait_signal(&helper->begin);
        if (!helper->job) return NULL;
        rows(helper->job,helper->job->ih/2,helper->job->ih);
        sem_post(&helper->done);
    }
}

JNIEXPORT jlong JNICALL
Java_com_mya1_transfer_ui_Yolo26_startHelper(JNIEnv *env,jclass cls) {
    Helper *helper=calloc(1,sizeof(*helper));
    if (!helper) return 0;
    if (sem_init(&helper->begin,0,0)) goto fail;
    if (sem_init(&helper->done,0,0)) goto destroy_begin;
    if (!pthread_create(&helper->thread,NULL,resize_worker,helper)) return (jlong)(intptr_t)helper;
    sem_destroy(&helper->done);
destroy_begin:
    sem_destroy(&helper->begin);
fail:
    free(helper);
    return 0;
}

JNIEXPORT void JNICALL
Java_com_mya1_transfer_ui_Yolo26_stopHelper(JNIEnv *env,jclass cls,jlong handle) {
    Helper *helper=(Helper*)(intptr_t)handle;
    if (!helper) return;
    helper->job=NULL;
    sem_post(&helper->begin);
    pthread_join(helper->thread,NULL);
    sem_destroy(&helper->begin);
    sem_destroy(&helper->done);
    free(helper);
}

JNIEXPORT jboolean JNICALL
Java_com_mya1_transfer_ui_Yolo26_resize(JNIEnv *env, jclass cls, jobject image, jobject input,
                                         jlong handle, jboolean bytes, jint iw, jint ih, jfloat sw, jfloat sh) {
    AndroidBitmapInfo info;
    void *pixels;
    uint8_t *dest = (*env)->GetDirectBufferAddress(env,input);
    if (iw<16 || iw>MAX_WIDTH || (iw%16)!=0 || ih<2 || ih>MAX_HEIGHT || (ih%2)!=0) return JNI_FALSE;
    int stride = iw*3*(bytes ? 1 : 4);
    if (!dest || (*env)->GetDirectBufferCapacity(env,input)<(jlong)stride*ih ||
        AndroidBitmap_getInfo(env,image,&info)!=ANDROID_BITMAP_RESULT_SUCCESS ||
        info.format!=ANDROID_BITMAP_FORMAT_RGBA_8888 || info.width<16 || info.height<2 ||
        info.width>4096 || info.height>4096 || !(sw>=1 && sw<=iw && sh>=1 && sh<=ih))
        return JNI_FALSE;
    int w=info.width, h=info.height;
    float dx=(iw-sw)*.5f, dy=(ih-sh)*.5f;
    float stepX=w/sw, stepY=h/sh;
    // Landscape: gather 16 RGB bytes per lookup, dropping alpha while
    // resizing. Reuse the same sampling table on every output scanline.
    int packed = bytes && sw==iw && stepX<=2.5f && ((iw*3)%16)==0;
    Group groups[MAX_WIDTH/4];
    int first=(int)(dx+.5f), last=iw-first;
    int count=packed ? iw*3/16 : (last-first+3)/4;
    for (int group=0;group<count;group++) {
        Group *g=&groups[group];
        uint8_t l[16],r[16],f[16];
        for (int i=0;i<16;i++) {
            int x=packed ? (group*16+i)/3 : first+group*4+i/4;
            int k=packed ? (group*16+i)%3 : i%4;
            float u=(x+.5f-dx)*stepX-.5f;
            if (u<0) u=0;
            if (u>w-1) u=w-1;
            int a=(int)u,b=a<w-1 ? a+1 : a;
            if (!i) g->start=a<w-16 ? a : w-16;
            if (b-g->start>=16) return JNI_FALSE;
            l[i]=(a-g->start)*4+k;
            r[i]=(b-g->start)*4+k;
            f[i]=(uint8_t)((u-a)*256);
        }
        g->left=vld1q_u8(l); g->right=vld1q_u8(r); g->weight=vld1q_u8(f);
    }
    if (AndroidBitmap_lockPixels(env,image,&pixels)!=ANDROID_BITMAP_RESULT_SUCCESS) return JNI_FALSE;
    ResizeJob job={pixels,dest,groups,info,iw,ih,packed,first,count,last,stride,bytes,h,dy,stepY};
    Helper *helper=(Helper*)(intptr_t)handle;
    if (helper) {
        helper->job=&job;
        sem_post(&helper->begin);
        rows(&job,0,ih/2);
        wait_signal(&helper->done);
    } else {
        rows(&job,0,ih);
    }
    AndroidBitmap_unlockPixels(env,image);
    return JNI_TRUE;
}

// Scan scores in contiguous rows for dynamic class counts (e.g. YOLOE-26l with 16 slots).
JNIEXPORT jint JNICALL
Java_com_mya1_transfer_ui_Yolo26_filterHeadN(JNIEnv *env, jclass cls, jobject output,
                                             jobject candidates, jfloat threshold,
                                             jint totalClasses, jint activeClasses) {
    const float *head = (*env)->GetDirectBufferAddress(env,output);
    float *dst = (*env)->GetDirectBufferAddress(env,candidates);
    if (!head || !dst || totalClasses < 1 || totalClasses > 256) return -1;
    if (activeClasses < 1) return 0;
    if (activeClasses > totalClasses) activeClasses = totalClasses;
    const int channels = 4 + totalClasses;
    jlong elements = (*env)->GetDirectBufferCapacity(env,output);
    if (elements <= 0 || elements % channels != 0) return -1;
    const int N = (int)(elements / channels);
    if ((*env)->GetDirectBufferCapacity(env,candidates) < 6 * N) return -1;
    int count = 0;
    const int endCh = 4 + activeClasses;
    for (int base = 0; base + 16 <= N; base += 16) {
        float32x4_t a = vdupq_n_f32(0), b = a, c = a, d = a;
        for (int j = 4; j < endCh; j++) {
            const float *row = head + j * N + base;
            a = vmaxq_f32(a, vld1q_f32(row));
            b = vmaxq_f32(b, vld1q_f32(row + 4));
            c = vmaxq_f32(c, vld1q_f32(row + 8));
            d = vmaxq_f32(d, vld1q_f32(row + 12));
        }
        if (vmaxvq_f32(vmaxq_f32(vmaxq_f32(a, b), vmaxq_f32(c, d))) < threshold) continue;
        float scores[16];
        vst1q_f32(scores, a); vst1q_f32(scores + 4, b);
        vst1q_f32(scores + 8, c); vst1q_f32(scores + 12, d);
        for (int k = 0; k < 16; k++) if (scores[k] >= threshold) {
            int i = base + k, label = 0;
            while (label < activeClasses - 1 && head[(4 + label) * N + i] != scores[k]) label++;
            *dst++ = label; *dst++ = scores[k];
            for (int j = 0; j < 4; j++) *dst++ = head[j * N + i];
            count++;
        }
    }
    for (int i = N - N % 16; i < N; i++) {
        int best = 4;
        for (int j = 5; j < endCh; j++) if (head[j * N + i] > head[best * N + i]) best = j;
        if (head[best * N + i] < threshold) continue;
        *dst++ = best - 4; *dst++ = head[best * N + i];
        for (int j = 0; j < 4; j++) *dst++ = head[j * N + i];
        count++;
    }
    return count;
}

// Scan scores in contiguous rows. Return only the anchors above the tracking gate.
JNIEXPORT jint JNICALL
Java_com_mya1_transfer_ui_Yolo26_filterHead(JNIEnv *env, jclass cls, jobject output,
                                          jobject candidates, jfloat threshold) {
    const float *head = (*env)->GetDirectBufferAddress(env,output);
    float *dst = (*env)->GetDirectBufferAddress(env,candidates);
    jlong elements=(*env)->GetDirectBufferCapacity(env,output);
    if (elements<=0 || elements%84!=0) return -1;
    const int N=(int)(elements/84);
    if (!head || !dst ||
        (*env)->GetDirectBufferCapacity(env,candidates)<6*N) return -1;
    // Most anchors are background. Find the class only for survivors.
    // Each vector maps to four adjacent anchors, not four classes.
    int count=0;
    for (int base=0;base+16<=N;base+=16) {
        float32x4_t a=vdupq_n_f32(0), b=a, c=a, d=a;
        for (int j=4;j<84;j++) {
            const float *row=head+j*N+base;
            a=vmaxq_f32(a,vld1q_f32(row));
            b=vmaxq_f32(b,vld1q_f32(row+4));
            c=vmaxq_f32(c,vld1q_f32(row+8));
            d=vmaxq_f32(d,vld1q_f32(row+12));
        }
        if (vmaxvq_f32(vmaxq_f32(vmaxq_f32(a,b),vmaxq_f32(c,d)))<threshold) continue;
        float scores[16];
        vst1q_f32(scores,a); vst1q_f32(scores+4,b);
        vst1q_f32(scores+8,c); vst1q_f32(scores+12,d);
        for (int k=0;k<16;k++) if (scores[k]>=threshold) {
            int i=base+k, label=0;
            while (label<79 && head[(4+label)*N+i]!=scores[k]) label++;
            *dst++=label; *dst++=scores[k];
            for (int j=0;j<4;j++) *dst++=head[j*N+i];
            count++;
        }
    }
    for (int i=N-N%16;i<N;i++) {
        int best=4;
        for (int j=5;j<84;j++) if (head[j*N+i]>head[best*N+i]) best=j;
        if (head[best*N+i]<threshold) continue;
        *dst++=best-4; *dst++=head[best*N+i];
        for (int j=0;j<4;j++) *dst++=head[j*N+i];
        count++;
    }
    return count;
}

// Only the calling thread is affected. Keep its original allowed CPUs, including
// any restrictions imposed by Android, for the lifetime of this live session.
JNIEXPORT jboolean JNICALL
Java_com_mya1_transfer_ui_Yolo26_liveAffinity(JNIEnv *env, jclass cls, jboolean enable) {
    static _Thread_local cpu_set_t original;
    static _Thread_local int pinned;
    if (enable && !pinned) {
        if (sched_getaffinity(0, sizeof(original), &original) != 0 ||
            !CPU_ISSET(5, &original) || CPU_COUNT(&original) < 2) return JNI_FALSE;
        cpu_set_t target;
        CPU_ZERO(&target);
        CPU_SET(5, &target);
        pinned = sched_setaffinity(0, sizeof(target), &target) == 0;
    } else if (!enable && pinned) {
        if (sched_setaffinity(0, sizeof(original), &original) == 0) pinned = 0;
    }
    return pinned ? JNI_TRUE : JNI_FALSE;
}

// Find complete row-aligned restart intervals. Validate RST order and EOI
// before allowing any part of a frame to be sent to a parallel decoder.
JNIEXPORT jboolean JNICALL
Java_com_mya1_transfer_ui_JpegBands_scan(JNIEnv *env,jclass cls,jbyteArray data,jint start,jint end,jintArray result) {
    int rows=(*env)->GetArrayLength(env,result)-1;
    if (rows<1 || rows>270 || start<0 || end<=start || end>(*env)->GetArrayLength(env,data)) return JNI_FALSE;
    jint offsets[271];
    offsets[0]=start;
    const uint8_t *src=(*env)->GetPrimitiveArrayCritical(env,data,NULL);
    if (!src) return JNI_FALSE;
    int n=1, ok=0;
    const uint8_t *p=src+start;
    while (p<src+end-1) {
        p=memchr(p,255,(size_t)(src+end-1-p));
        if (!p) break;
        int marker=p[1];
        p+=2;
        if (marker==0) continue;
        if (marker==0xd9 && n==rows) { offsets[n]=p-src; ok=1; break; }
        if (n>=rows || marker!=0xd0+(n-1)%8) break;
        offsets[n++]=p-src;
    }
    (*env)->ReleasePrimitiveArrayCritical(env,data,(void*)src,JNI_ABORT);
    if (ok) (*env)->SetIntArrayRegion(env,result,0,rows+1,offsets);
    return ok ? JNI_TRUE : JNI_FALSE;
}
JNIEXPORT void JNICALL Java_com_mya1_transfer_ui_BandDecoder_pin(JNIEnv *env,jclass cls,jint index){
 if (index<1 || index>3) return;
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(index,&mask);
    sched_setaffinity(0,sizeof(mask),&mask);
}

JNIEXPORT jboolean JNICALL
Java_com_mya1_transfer_ui_BandDecoder_copyRows(JNIEnv *env,jclass cls,jobject src,jobject dest,jint y,jint pos,jint rows) {
    AndroidBitmapInfo a,b;
    void *s,*d;
    if (AndroidBitmap_getInfo(env,src,&a) || AndroidBitmap_getInfo(env,dest,&b) ||
        a.format!=ANDROID_BITMAP_FORMAT_RGBA_8888 || b.format!=a.format || a.width!=b.width ||
        y<0 || pos<0 || rows<=0 || (size_t)y+rows>a.height || (size_t)pos+rows>b.height ||
        AndroidBitmap_lockPixels(env,src,&s)) return JNI_FALSE;
    if (AndroidBitmap_lockPixels(env,dest,&d)) {
        AndroidBitmap_unlockPixels(env,src);
        return JNI_FALSE;
    }
    const uint8_t *from=(uint8_t*)s+(size_t)y*a.stride;
    uint8_t *to=(uint8_t*)d+(size_t)pos*b.stride;
    size_t width=a.width*4u;
    if (width==a.stride && width==b.stride) memcpy(to,from,width*rows);
    else for (int i=0;i<rows;i++) memcpy(to+(size_t)i*b.stride,from+(size_t)i*a.stride,width);
    AndroidBitmap_unlockPixels(env,dest);
    AndroidBitmap_unlockPixels(env,src);
    return JNI_TRUE;
}

// ============================================================================
// EdgeTAM HTP v79 fast pre/post-processing kernels (clean FLOAT32 I/O)
// ============================================================================

#include <math.h>

// Resize RGBA_8888 Bitmap -> UINT8 [1, 3, ih, iw] planar NCHW RGB (0..255).
JNIEXPORT jboolean JNICALL
Java_com_mya1_transfer_ui_EdgeTam_resizeNchwU8(JNIEnv *env, jclass cls, jobject image, jobject dstBuf, jint iw, jint ih) {
    AndroidBitmapInfo info;
    void *pixels;
    uint8_t *dst = (*env)->GetDirectBufferAddress(env, dstBuf);
    if (!dst || iw < 16 || ih < 16 || iw > 1024 || ih > 1024 ||
        (*env)->GetDirectBufferCapacity(env, dstBuf) < (jlong)3 * iw * ih ||
        AndroidBitmap_getInfo(env, image, &info) != ANDROID_BITMAP_RESULT_SUCCESS ||
        info.format != ANDROID_BITMAP_FORMAT_RGBA_8888 || info.width < 2 || info.height < 2 ||
        AndroidBitmap_lockPixels(env, image, &pixels) != ANDROID_BITMAP_RESULT_SUCCESS)
        return JNI_FALSE;

    const int w = (int)info.width, h = (int)info.height;
    const size_t plane = (size_t)iw * ih;
    uint8_t *dstR = dst;
    uint8_t *dstG = dst + plane;
    uint8_t *dstB = dst + 2 * plane;

    if (w == iw && (iw & 15) == 0) {
        for (int y = 0; y < ih; y++) {
            float fy = ((y + 0.5f) * h / (float)ih) - 0.5f;
            if (fy < 0.0f) fy = 0.0f;
            if (fy > h - 1.0f) fy = (float)(h - 1);
            int y0 = (int)fy;
            int y1 = y0 < h - 1 ? y0 + 1 : y0;
            uint8_t wy = (uint8_t)((fy - y0) * 256.0f);
            const uint8_t *rowA = (const uint8_t *)pixels + (size_t)y0 * info.stride;
            const uint8_t *rowB = (const uint8_t *)pixels + (size_t)y1 * info.stride;
            uint8_t *oR = dstR + (size_t)y * iw;
            uint8_t *oG = dstG + (size_t)y * iw;
            uint8_t *oB = dstB + (size_t)y * iw;
            if (wy == 0 || y0 == y1) {
                for (int x = 0; x < iw; x += 16) {
                    uint8x16x4_t p = vld4q_u8(rowA + x * 4);
                    vst1q_u8(oR + x, p.val[0]);
                    vst1q_u8(oG + x, p.val[1]);
                    vst1q_u8(oB + x, p.val[2]);
                }
            } else {
                uint8x16_t vwy = vdupq_n_u8(wy);
                for (int x = 0; x < iw; x += 16) {
                    uint8x16x4_t a = vld4q_u8(rowA + x * 4);
                    uint8x16x4_t b = vld4q_u8(rowB + x * 4);
                    vst1q_u8(oR + x, blend(a.val[0], b.val[0], vwy));
                    vst1q_u8(oG + x, blend(a.val[1], b.val[1], vwy));
                    vst1q_u8(oB + x, blend(a.val[2], b.val[2], vwy));
                }
            }
        }
    } else {
        int x0Tbl[1024], x1Tbl[1024];
        uint16_t wxTbl[1024];
        for (int x = 0; x < iw; x++) {
            float fx = ((x + 0.5f) * w / (float)iw) - 0.5f;
            if (fx < 0.0f) fx = 0.0f;
            if (fx > w - 1.0f) fx = (float)(w - 1);
            int ix = (int)fx;
            x0Tbl[x] = ix * 4;
            x1Tbl[x] = (ix < w - 1 ? ix + 1 : ix) * 4;
            wxTbl[x] = (uint16_t)((fx - ix) * 256.0f + 0.5f);
        }
        for (int y = 0; y < ih; y++) {
            float fy = ((y + 0.5f) * h / (float)ih) - 0.5f;
            if (fy < 0.0f) fy = 0.0f;
            if (fy > h - 1.0f) fy = (float)(h - 1);
            int y0 = (int)fy;
            int y1 = y0 < h - 1 ? y0 + 1 : y0;
            uint32_t wy = (uint32_t)((fy - y0) * 256.0f + 0.5f);
            uint32_t wy0 = 256 - wy;
            const uint8_t *rowA = (const uint8_t *)pixels + (size_t)y0 * info.stride;
            const uint8_t *rowB = (const uint8_t *)pixels + (size_t)y1 * info.stride;
            uint8_t *oR = dstR + (size_t)y * iw;
            uint8_t *oG = dstG + (size_t)y * iw;
            uint8_t *oB = dstB + (size_t)y * iw;
            for (int x = 0; x < iw; x++) {
                int i0 = x0Tbl[x], i1 = x1Tbl[x];
                uint32_t wx = wxTbl[x], wx0 = 256 - wx;
                uint32_t w00 = wy0 * wx0, w01 = wy0 * wx, w10 = wy * wx0, w11 = wy * wx;
                oR[x] = (uint8_t)((rowA[i0] * w00 + rowA[i1] * w01 + rowB[i0] * w10 + rowB[i1] * w11 + 32768) >> 16);
                oG[x] = (uint8_t)((rowA[i0+1] * w00 + rowA[i1+1] * w01 + rowB[i0+1] * w10 + rowB[i1+1] * w11 + 32768) >> 16);
                oB[x] = (uint8_t)((rowA[i0+2] * w00 + rowA[i1+2] * w01 + rowB[i0+2] * w10 + rowB[i1+2] * w11 + 32768) >> 16);
            }
        }
    }
    AndroidBitmap_unlockPixels(env, image);
    return JNI_TRUE;
}

// Resize RGBA_8888 Bitmap -> FLOAT32 [1, 3, ih, iw] planar NCHW RGB in [0, 1].
JNIEXPORT jboolean JNICALL
Java_com_mya1_transfer_ui_EdgeTam_resizeNchwFloat(JNIEnv *env, jclass cls, jobject image, jobject dstBuf, jint iw, jint ih) {
    AndroidBitmapInfo info;
    void *pixels;
    float *dst = (*env)->GetDirectBufferAddress(env, dstBuf);
    if (!dst || iw < 16 || ih < 16 || iw > 1024 || ih > 1024 ||
        (*env)->GetDirectBufferCapacity(env, dstBuf) < (jlong)3 * iw * ih ||
        AndroidBitmap_getInfo(env, image, &info) != ANDROID_BITMAP_RESULT_SUCCESS ||
        info.format != ANDROID_BITMAP_FORMAT_RGBA_8888 || info.width < 2 || info.height < 2 ||
        AndroidBitmap_lockPixels(env, image, &pixels) != ANDROID_BITMAP_RESULT_SUCCESS)
        return JNI_FALSE;

    const int w = (int)info.width, h = (int)info.height;
    const size_t plane = (size_t)iw * ih;
    float *dstR = dst;
    float *dstG = dst + plane;
    float *dstB = dst + 2 * plane;
    const float inv255 = 1.0f / 255.0f;

    if (w == iw && (iw & 15) == 0) {
        for (int y = 0; y < ih; y++) {
            float fy = ((y + 0.5f) * h / (float)ih) - 0.5f;
            if (fy < 0.0f) fy = 0.0f;
            if (fy > h - 1.0f) fy = (float)(h - 1);
            int y0 = (int)fy;
            int y1 = y0 < h - 1 ? y0 + 1 : y0;
            uint8_t wy = (uint8_t)((fy - y0) * 256.0f);
            const uint8_t *rowA = (const uint8_t *)pixels + (size_t)y0 * info.stride;
            const uint8_t *rowB = (const uint8_t *)pixels + (size_t)y1 * info.stride;
            float *oR = dstR + (size_t)y * iw;
            float *oG = dstG + (size_t)y * iw;
            float *oB = dstB + (size_t)y * iw;
            uint8x16_t vwy = vdupq_n_u8(wy);
            for (int x = 0; x < iw; x += 16) {
                uint8x16x4_t a = vld4q_u8(rowA + x * 4);
                uint8x16_t r8, g8, b8;
                if (wy == 0 || y0 == y1) {
                    r8 = a.val[0]; g8 = a.val[1]; b8 = a.val[2];
                } else {
                    uint8x16x4_t b = vld4q_u8(rowB + x * 4);
                    r8 = blend(a.val[0], b.val[0], vwy);
                    g8 = blend(a.val[1], b.val[1], vwy);
                    b8 = blend(a.val[2], b.val[2], vwy);
                }
                uint16x8_t rlo = vmovl_u8(vget_low_u8(r8)), rhi = vmovl_high_u8(r8);
                uint16x8_t glo = vmovl_u8(vget_low_u8(g8)), ghi = vmovl_high_u8(g8);
                uint16x8_t blo = vmovl_u8(vget_low_u8(b8)), bhi = vmovl_high_u8(b8);
                vst1q_f32(oR + x,      norm(vget_low_u16(rlo)));
                vst1q_f32(oR + x + 4,  norm(vget_high_u16(rlo)));
                vst1q_f32(oR + x + 8,  norm(vget_low_u16(rhi)));
                vst1q_f32(oR + x + 12, norm(vget_high_u16(rhi)));
                vst1q_f32(oG + x,      norm(vget_low_u16(glo)));
                vst1q_f32(oG + x + 4,  norm(vget_high_u16(glo)));
                vst1q_f32(oG + x + 8,  norm(vget_low_u16(ghi)));
                vst1q_f32(oG + x + 12, norm(vget_high_u16(ghi)));
                vst1q_f32(oB + x,      norm(vget_low_u16(blo)));
                vst1q_f32(oB + x + 4,  norm(vget_high_u16(blo)));
                vst1q_f32(oB + x + 8,  norm(vget_low_u16(bhi)));
                vst1q_f32(oB + x + 12, norm(vget_high_u16(bhi)));
            }
        }
    } else {
        int x0Tbl[1024], x1Tbl[1024];
        uint16_t wxTbl[1024];
        for (int x = 0; x < iw; x++) {
            float fx = ((x + 0.5f) * w / (float)iw) - 0.5f;
            if (fx < 0.0f) fx = 0.0f;
            if (fx > w - 1.0f) fx = (float)(w - 1);
            int ix = (int)fx;
            x0Tbl[x] = ix * 4;
            x1Tbl[x] = (ix < w - 1 ? ix + 1 : ix) * 4;
            wxTbl[x] = (uint16_t)((fx - ix) * 256.0f + 0.5f);
        }
        const float scale = inv255 / 65536.0f;
        for (int y = 0; y < ih; y++) {
            float fy = ((y + 0.5f) * h / (float)ih) - 0.5f;
            if (fy < 0.0f) fy = 0.0f;
            if (fy > h - 1.0f) fy = (float)(h - 1);
            int y0 = (int)fy;
            int y1 = y0 < h - 1 ? y0 + 1 : y0;
            uint32_t wy = (uint32_t)((fy - y0) * 256.0f + 0.5f);
            uint32_t wy0 = 256 - wy;
            const uint8_t *rowA = (const uint8_t *)pixels + (size_t)y0 * info.stride;
            const uint8_t *rowB = (const uint8_t *)pixels + (size_t)y1 * info.stride;
            float *oR = dstR + (size_t)y * iw;
            float *oG = dstG + (size_t)y * iw;
            float *oB = dstB + (size_t)y * iw;
            for (int x = 0; x < iw; x++) {
                int i0 = x0Tbl[x], i1 = x1Tbl[x];
                uint32_t wx = wxTbl[x], wx0 = 256 - wx;
                uint32_t w00 = wy0 * wx0, w01 = wy0 * wx, w10 = wy * wx0, w11 = wy * wx;
                oR[x] = (rowA[i0] * w00 + rowA[i1] * w01 + rowB[i0] * w10 + rowB[i1] * w11) * scale;
                oG[x] = (rowA[i0+1] * w00 + rowA[i1+1] * w01 + rowB[i0+1] * w10 + rowB[i1+1] * w11) * scale;
                oB[x] = (rowA[i0+2] * w00 + rowA[i1+2] * w01 + rowB[i0+2] * w10 + rowB[i1+2] * w11) * scale;
            }
        }
    }
    AndroidBitmap_unlockPixels(env, image);
    return JNI_TRUE;
}

// SAMURAI multi-mask selector:
// - Frame 0 (predW <= 0): photography whole-object prior avoids locking onto tiny 10px decals/buttons
//   or giant >50% background masks when a clean whole subject candidate exists.
// - Tracking frames (predW > 0): combines decoder IoU score with Kalman predicted bbox IoU (SAMURAI).
JNIEXPORT jint JNICALL
Java_com_mya1_transfer_ui_EdgeTam_pickSamuraiMask(JNIEnv *env, jclass cls, jobject masksBuf,
                                                  jobject scoresBuf, jint numMasks, jint mw, jint mh,
                                                  jfloat predX, jfloat predY, jfloat predW, jfloat predH) {
    if (numMasks <= 1) return 0;
    const float *base = (*env)->GetDirectBufferAddress(env, masksBuf);
    const float *scores = (*env)->GetDirectBufferAddress(env, scoresBuf);
    if (!base || !scores || (*env)->GetDirectBufferCapacity(env, masksBuf) < (jlong)numMasks * mw * mh ||
        (*env)->GetDirectBufferCapacity(env, scoresBuf) < numMasks) return 0;

    int best = 0;
    float bestScore = -1e9f;
    const int useMotion = (predW > 0.0f && predH > 0.0f);
    const float px0 = predX - predW * 0.5f, py0 = predY - predH * 0.5f;
    const float px1 = predX + predW * 0.5f, py1 = predY + predH * 0.5f;
    const float pArea = predW * predH;
    const size_t stride = (size_t)mw * mh;
    const float totalSamples = (float)((mw / 2) * (mh / 2));

    for (int k = 0; k < numMasks; k++) {
        float sc = scores[k];
        const float *m = base + (size_t)k * stride;
        int minX = mw, minY = mh, maxX = -1, maxY = -1, cnt = 0;
        for (int y = 0; y < mh; y += 2) {
            const float *row = m + (size_t)y * mw;
            for (int x = 0; x < mw; x += 2) {
                if (row[x] > 0.0f) {
                    cnt++;
                    if (x < minX) minX = x;
                    if (x > maxX) maxX = x;
                    if (y < minY) minY = y;
                    if (y > maxY) maxY = y;
                }
            }
        }
        float combined;
        if (!useMotion) {
            float frac = totalSamples > 0.0f ? (float)cnt / totalSamples : 0.0f;
            // Frame 0 click prior: prefer whole/medium subjects (0.6%..45% of frame) over tiny patches (<0.5%)
            float prior = 0.0f;
            if (frac < 0.005f) prior = -0.35f;
            else if (frac < 0.015f) prior = -0.10f;
            else if (frac <= 0.45f) prior = 0.12f;
            else if (frac > 0.65f) prior = -0.30f;
            combined = sc + prior;
        } else {
            float kfIou = 0.0f;
            if (maxX >= minX) {
                float mx0 = (float)minX / mw, my0 = (float)minY / mh;
                float mx1 = (float)(maxX + 2) / mw, my1 = (float)(maxY + 2) / mh;
                float ix0 = mx0 > px0 ? mx0 : px0, iy0 = my0 > py0 ? my0 : py0;
                float ix1 = mx1 < px1 ? mx1 : px1, iy1 = my1 < py1 ? my1 : py1;
                if (ix1 > ix0 && iy1 > iy0) {
                    float inter = (ix1 - ix0) * (iy1 - iy0);
                    float uni = (mx1 - mx0) * (my1 - my0) + pArea - inter;
                    if (uni > 1e-6f) kfIou = inter / uni;
                }
            }
            combined = 0.30f * kfIou + 0.70f * sc;
        }
        if (combined > bestScore) { bestScore = combined; best = k; }
    }
    return best;
}

// Single-pass mw*mh float mask post-processing:
// - Computes foreground count, bbox, interior-guaranteed aim point -> statsOut[7]
// - Draws translucent cyan mask + crisp contour glow into overlayBmp (mw*mh RGBA_8888)
// - Optionally upsamples (bilinear) into iw*ih FLOAT32 maskForMemBuf for memory_encoder
JNIEXPORT void JNICALL
Java_com_mya1_transfer_ui_EdgeTam_postMaskFloat(JNIEnv *env, jclass cls, jobject masksBuf,
                                                jint maskIdx, jint mw, jint mh,
                                                jobject maskForMemBuf, jint iw, jint ih,
                                                jboolean binarize, jboolean absent,
                                                jobject overlayBmp, jfloatArray statsOut) {
    const float *base = (*env)->GetDirectBufferAddress(env, masksBuf);
    const size_t maskPixels = (size_t)mw * mh;
    if (!base || mw < 16 || mh < 16 || maskIdx < 0 ||
        (*env)->GetDirectBufferCapacity(env, masksBuf) < (jlong)(maskIdx + 1) * (jlong)maskPixels) return;
    const float *m = base + (size_t)maskIdx * maskPixels;

    int fgCount = 0;
    int minX = mw, minY = mh, maxX = -1, maxY = -1;
    double sumX = 0.0, sumY = 0.0;

    if (!absent) {
        for (int y = 0; y < mh; y++) {
            const float *row = m + (size_t)y * mw;
            for (int x = 0; x < mw; x++) {
                if (row[x] > 0.0f) {
                    fgCount++;
                    if (x < minX) minX = x;
                    if (x > maxX) maxX = x;
                    if (y < minY) minY = y;
                    if (y > maxY) maxY = y;
                    sumX += x;
                    sumY += y;
                }
            }
        }
    }

    float aimX = 0.5f, aimY = 0.5f;
    if (fgCount > 0) {
        // Round only for mask lookup. On a 192-wide mask one whole cell
        // corresponds to over five pixels of the camera's preview.
        double centerX = sumX / fgCount, centerY = sumY / fgCount;
        int cx = (int)(centerX + 0.5);
        int cy = (int)(centerY + 0.5);
        if (cx < 0) cx = 0; else if (cx >= mw) cx = mw - 1;
        if (cy < 0) cy = 0; else if (cy >= mh) cy = mh - 1;
        if (m[(size_t)cy * mw + cx] <= 0.0f) {
            int bestD2 = 1 << 30, bestX = cx, bestY = cy;
            for (int y = minY; y <= maxY; y++) {
                const float *row = m + (size_t)y * mw;
                int dy = y - cy;
                for (int x = minX; x <= maxX; x++) {
                    if (row[x] > 0.0f) {
                        int dx = x - cx;
                        int d2 = dx * dx + dy * dy;
                        if (d2 < bestD2) { bestD2 = d2; bestX = x; bestY = y; }
                    }
                }
            }
            centerX = bestX; centerY = bestY;
        }
        aimX = (float)((centerX + 0.5) / mw);
        aimY = (float)((centerY + 0.5) / mh);
    }

    if (statsOut) {
        jfloat st[7] = {
            (jfloat)fgCount,
            aimX, aimY,
            fgCount > 0 ? (float)minX / mw : 0.0f,
            fgCount > 0 ? (float)minY / mh : 0.0f,
            fgCount > 0 ? (float)(maxX + 1) / mw : 0.0f,
            fgCount > 0 ? (float)(maxY + 1) / mh : 0.0f
        };
        (*env)->SetFloatArrayRegion(env, statsOut, 0, 7, st);
    }

    if (overlayBmp) {
        AndroidBitmapInfo info;
        void *px;
        if (AndroidBitmap_getInfo(env, overlayBmp, &info) == ANDROID_BITMAP_RESULT_SUCCESS &&
            (int)info.width == mw && (int)info.height == mh && info.format == ANDROID_BITMAP_FORMAT_RGBA_8888 &&
            AndroidBitmap_lockPixels(env, overlayBmp, &px) == ANDROID_BITMAP_RESULT_SUCCESS) {
            const uint32_t FILL_COL = (88u << 24) | (255u << 16) | (229u << 8) | 0u;
            const uint32_t EDGE_COL = (240u << 24) | (255u << 16) | (255u << 8) | 40u;
            for (int y = 0; y < mh; y++) {
                uint32_t *outRow = (uint32_t *)((uint8_t *)px + (size_t)y * info.stride);
                if (absent || fgCount == 0) {
                    memset(outRow, 0, (size_t)mw * 4);
                    continue;
                }
                const float *row = m + (size_t)y * mw;
                for (int x = 0; x < mw; x++) {
                    if (row[x] <= 0.0f) {
                        outRow[x] = 0;
                    } else {
                        int edge = (x == 0 || x == mw - 1 || y == 0 || y == mh - 1 ||
                                    row[x-1] <= 0.0f || row[x+1] <= 0.0f ||
                                    m[(size_t)(y-1)*mw + x] <= 0.0f || m[(size_t)(y+1)*mw + x] <= 0.0f);
                        outRow[x] = edge ? EDGE_COL : FILL_COL;
                    }
                }
            }
            AndroidBitmap_unlockPixels(env, overlayBmp);
        }
    }

    if (maskForMemBuf) {
        float *dst = (*env)->GetDirectBufferAddress(env, maskForMemBuf);
        if (dst && iw >= 16 && ih >= 16 && (*env)->GetDirectBufferCapacity(env, maskForMemBuf) >= (jlong)iw * ih) {
            if (absent) {
                memset(dst, 0, (size_t)iw * ih * sizeof(float));
                return;
            }
            const float sx = (float)mw / (float)iw;
            const float sy = (float)mh / (float)ih;
            const float maxFx = (float)(mw - 1);
            const float maxFy = (float)(mh - 1);
            for (int y = 0; y < ih; y++) {
                float fy = (y + 0.5f) * sy - 0.5f;
                if (fy < 0.0f) fy = 0.0f;
                if (fy > maxFy) fy = maxFy;
                int y0 = (int)fy, y1 = y0 < mh - 1 ? y0 + 1 : mh - 1;
                float wy = fy - y0, wy0 = 1.0f - wy;
                const float *r0 = m + (size_t)y0 * mw;
                const float *r1 = m + (size_t)y1 * mw;
                float *out = dst + (size_t)y * iw;
                for (int x = 0; x < iw; x++) {
                    float fx = (x + 0.5f) * sx - 0.5f;
                    if (fx < 0.0f) fx = 0.0f;
                    if (fx > maxFx) fx = maxFx;
                    int x0 = (int)fx, x1 = x0 < mw - 1 ? x0 + 1 : mw - 1;
                    float wx = fx - x0, wx0 = 1.0f - wx;
                    float logit = (r0[x0] * wx0 + r0[x1] * wx) * wy0 +
                                  (r1[x0] * wx0 + r1[x1] * wx) * wy;
                    if (binarize) {
                        out[x] = logit > 0.0f ? 1.0f : 0.0f;
                    } else {
                        if (logit > 20.0f) out[x] = 1.0f;
                        else if (logit < -20.0f) out[x] = 0.0f;
                        else out[x] = 1.0f / (1.0f + expf(-logit));
                    }
                }
            }
        }
    }
}
