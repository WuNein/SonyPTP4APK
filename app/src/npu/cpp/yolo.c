#define _GNU_SOURCE
#include <sched.h>
#include <android/bitmap.h>
#include <arm_neon.h>
#include <jni.h>
#include <stdint.h>
#include <string.h>

#define WIDTH 640
#define HEIGHT 448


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

static inline void normalize_row(float *dest, const uint8_t *row) {
    for (int x=0;x<WIDTH;x+=8) {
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
    int packed,first,count,last,stride,bytes,h;
    float dy,stepY;
} ResizeJob;

static void rows(const ResizeJob *job,int start,int end) {
    int packed=job->packed,first=job->first,count=job->count,last=job->last;
    int stride=job->stride,bytes=job->bytes,h=job->h;
    const uint8_t *pixels=job->pixels;
    uint8_t *dest=job->dest+start*stride;
    const Group *groups=job->groups;
    AndroidBitmapInfo info=job->info;
    float dy=job->dy,stepY=job->stepY;
    uint8_t line[4*(WIDTH+4)];
    for (int y=start;y<end;y++,dest+=stride) {
        if (y+.5f<dy || y+.5f>=HEIGHT-dy) {
            if (bytes) memset(dest,114,stride);
            else for (int i=0;i<WIDTH*3;i++) ((float*)dest)[i]=114.f/255.f;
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
            for (int x=0;x<WIDTH;x+=16) {
                uint8x16x4_t rgba = vld4q_u8(line+4*x);
                uint8x16x3_t rgb = {{rgba.val[0],rgba.val[1],rgba.val[2]}};
                vst3q_u8(dest+3*x,rgb);
            }
        } else normalize_row((float*)dest,line);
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
        rows(helper->job,HEIGHT/2,HEIGHT);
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
                                         jlong handle, jboolean bytes, jfloat sw, jfloat sh) {
    AndroidBitmapInfo info;
    void *pixels;
    uint8_t *dest = (*env)->GetDirectBufferAddress(env,input);
    int stride = WIDTH*3*(bytes ? 1 : 4);
    if (!dest || (*env)->GetDirectBufferCapacity(env,input)<stride*HEIGHT ||
        AndroidBitmap_getInfo(env,image,&info)!=ANDROID_BITMAP_RESULT_SUCCESS ||
        info.format!=ANDROID_BITMAP_FORMAT_RGBA_8888 || info.width<16 || info.height<2 ||
        info.width>4096 || info.height>4096 || !(sw>=1 && sw<=WIDTH && sh>=1 && sh<=HEIGHT))
        return JNI_FALSE;
    int w=info.width, h=info.height;
    float dx=(WIDTH-sw)*.5f, dy=(HEIGHT-sh)*.5f;
    float stepX=w/sw, stepY=h/sh;
    // Landscape: gather 16 RGB bytes per lookup, dropping alpha while
    // resizing. Reuse the same sampling table on every output scanline.
    int packed = bytes && sw==WIDTH && stepX<=2.5f;
    Group groups[WIDTH/4];
    int first=(int)(dx+.5f), last=WIDTH-first;
    int count=packed ? WIDTH*3/16 : (last-first+3)/4;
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
    ResizeJob job={pixels,dest,groups,info,packed,first,count,last,stride,bytes,h,dy,stepY};
    Helper *helper=(Helper*)(intptr_t)handle;
    if (helper) {
        helper->job=&job;
        sem_post(&helper->begin);
        rows(&job,0,HEIGHT/2);
        wait_signal(&helper->done);
    } else {
        rows(&job,0,HEIGHT);
    }
    AndroidBitmap_unlockPixels(env,image);
    return JNI_TRUE;
}

// Direct RGB packing for the 480x320 model. No intermediate resized bitmap
// for a half-sized 1024x680 preview. Use the actual Android row stride.
JNIEXPORT jboolean JNICALL
Java_com_mya1_transfer_ui_Yolo26_centerRgb(JNIEnv *env, jclass cls, jobject image, jobject input) {
    AndroidBitmapInfo info;
    void *pixels;
    uint8_t *dest = (*env)->GetDirectBufferAddress(env,input);
    if (!dest || (*env)->GetDirectBufferCapacity(env,input)<480*320*3 ||
        AndroidBitmap_getInfo(env,image,&info)!=ANDROID_BITMAP_RESULT_SUCCESS ||
        info.format!=ANDROID_BITMAP_FORMAT_RGBA_8888 || info.width<480 || info.height<320 ||
        AndroidBitmap_lockPixels(env,image,&pixels)!=ANDROID_BITMAP_RESULT_SUCCESS) return JNI_FALSE;
    const uint8_t *src=(uint8_t*)pixels+((info.height-320)/2)*(size_t)info.stride+((info.width-480)/2)*4;
    for (int y=0;y<320;y++) {
        const uint8_t *row=src+y*(size_t)info.stride;
        for (int x=0;x<480;x+=16) {
            uint8x16x4_t rgba=vld4q_u8(row+4*x);
            uint8x16x3_t rgb={{rgba.val[0],rgba.val[1],rgba.val[2]}};
            vst3q_u8(dest,rgb);
            dest+=48;
        }
    }
    AndroidBitmap_unlockPixels(env,image);
    return JNI_TRUE;
}

// Scan scores in contiguous rows for dynamic class counts (e.g. YOLOE-26s with 16 slots).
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
    if (elements!=84*5880 && elements!=84*3150) return -1;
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
