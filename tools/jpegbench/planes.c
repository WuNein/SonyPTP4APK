#include <jni.h>
#include <stdio.h>
#include <setjmp.h>
#include <jpeglib.h>
#include <time.h>
#include <arm_neon.h>
#include <string.h>

// Lab only. Reuse the same allocations across both decoders and alternate order.
typedef struct { struct jpeg_error_mgr err; jmp_buf stop; } Error;
static void reject(j_common_ptr c) { longjmp(((Error*)c->err)->stop,1); }
static int64_t now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return t.tv_sec*1000000000LL + t.tv_nsec;
}
static int read_image(j_decompress_ptr c, Error *e, uint8_t *src, int n,
                      int w, int h, uint8_t *out, int raw) {
    c->err=jpeg_std_error(&e->err);
    e->err.error_exit=reject;
    if(setjmp(e->stop)) return 0;
    jpeg_create_decompress(c);
    jpeg_mem_src(c,src,n);
    if(jpeg_read_header(c,TRUE)!=JPEG_HEADER_OK || c->image_width!=1024 ||
       c->image_height!=680 || c->num_components!=3 || c->comps_in_scan!=3 ||
       c->progressive_mode || c->arith_code || c->jpeg_color_space!=JCS_YCbCr ||
       c->data_precision!=8) return 0;
    for(int i=0;i<3;i++) if(c->comp_info[i].h_samp_factor!=(i?1:2) ||
                              c->comp_info[i].v_samp_factor!=1) return 0;
    c->scale_num=1;
    c->scale_denom=1024/w;
    c->raw_data_out=raw;
    c->out_color_space=raw?JCS_YCbCr:JCS_EXT_RGBA;
    if(!jpeg_start_decompress(c) || c->output_width!=w || c->output_height!=h) return 0;
    if(raw) {
        int lines=w/128;
        for(int i=0;i<3;i++) if(c->comp_info[i].downsampled_width!=(i?w/2:w) ||
                c->comp_info[i].downsampled_height!=h) return 0;
        uint8_t *rows[3][8];
        JSAMPARRAY planes[3]={rows[0],rows[1],rows[2]};
        for(int y=0;y<h;y+=lines) {
            for(int j=0;j<lines;j++) {
                rows[0][j]=out+(y+j)*w;
                rows[1][j]=out+w*h+(y+j)*(w/2);
                rows[2][j]=out+w*h*3/2+(y+j)*(w/2);
            }
            if(jpeg_read_raw_data(c,planes,lines)!=lines) return 0;
        }
    } else {
        while(c->output_scanline<h) {
            JSAMPROW line=out+c->output_scanline*w*4;
            if(!jpeg_read_scanlines(c,&line,1)) return 0;
        }
    }
    return jpeg_finish_decompress(c) && !e->err.num_warnings;
}
static inline uint8x16_t interpolate(const uint8_t *p) {
    uint16x8_t base=vmull_u8(vld1_u8(p),vdup_n_u8(3));
    uint8x8_t a=vshrn_n_u16(vaddq_u16(vaddw_u8(base,vld1_u8(p-1)),vdupq_n_u16(1)),2);
    uint8x8_t b=vrshrn_n_u16(vaddw_u8(base,vld1_u8(p+1)),2);
    uint8x8x2_t pair=vzip_u8(a,b);
    return vcombine_u8(pair.val[0],pair.val[1]);
}
static inline int16x8_t green(int16x8_t u,int16x8_t v) {
    int32x4_t a=vmull_n_s16(vget_low_s16(u),-22554);
    int32x4_t b=vmull_high_n_s16(u,-22554);
    a=vmlal_n_s16(a,vget_low_s16(v),18734);
    b=vmlal_high_n_s16(b,v,18734);
    return vsubq_s16(vcombine_s16(vrshrn_n_s32(a,16),vrshrn_n_s32(b,16)),v);
}
static inline uint8x8x3_t rgb8(uint8x8_t l,uint8x8_t cb,uint8x8_t cr) {
    int16x8_t y=vreinterpretq_s16_u16(vmovl_u8(l));
    int16x8_t u=vreinterpretq_s16_u16(vsubl_u8(cb,vdup_n_u8(128)));
    int16x8_t v=vreinterpretq_s16_u16(vsubl_u8(cr,vdup_n_u8(128)));
    int16x8_t r=vaddq_s16(v,vcombine_s16(
            vrshrn_n_s32(vmull_n_s16(vget_low_s16(v),26345),16),
            vrshrn_n_s32(vmull_high_n_s16(v,26345),16)));
    int16x8_t b=vaddq_s16(vshlq_n_s16(u,1),vqrdmulhq_n_s16(u,-7471));
    return (uint8x8x3_t){{vqmovun_s16(vaddq_s16(y,r)),vqmovun_s16(vaddq_s16(y,green(u,v))),
                          vqmovun_s16(vaddq_s16(y,b))}};
}
static void crop(uint8_t *src,uint8_t *dst,int raw) {
    for(int y=10;y<330;y++) for(int x=16;x<496;x+=16) {
        int off=y*512+x;
        if(raw) {
            uint8_t *p=src+512*340+off/2;
            uint8x16_t u=interpolate(p),v=interpolate(p+256*340);
            vst3_u8(dst,rgb8(vld1_u8(src+off),vget_low_u8(u),vget_low_u8(v)));
            vst3_u8(dst+24,rgb8(vld1_u8(src+off+8),vget_high_u8(u),vget_high_u8(v)));
        } else {
            uint8x16x4_t a=vld4q_u8(src+off*4);
            vst3q_u8(dst,((uint8x16x3_t){{a.val[0],a.val[1],a.val[2]}}));
        }
        dst+=48;
    }
}
JNIEXPORT jboolean JNICALL Java_com_mya1_transfer_ui_PlaneTrial_run(
        JNIEnv *env,jclass cls,jbyteArray src,jint off,jint n,jobject storage,jint index,jlongArray times) {
    if(off<0 || n<4 || off>(*env)->GetArrayLength(env,src)-n || (*env)->GetArrayLength(env,times)<6 ||
       (*env)->GetDirectBufferCapacity(env,storage)<6*1024*1024) return JNI_FALSE;
    uint8_t *base=(*env)->GetDirectBufferAddress(env,storage);
    if(!base) return JNI_FALSE;
    jbyte *data=(*env)->GetByteArrayElements(env,src,NULL);
    if(!data) return JNI_FALSE;
    int half=index&1, w=half?512:1024,h=half?340:680;
    jlong stats[6]={0};
    int ok=1;
    for(int pass=0;pass<2;pass++) {
        int raw=pass^((index>>1)&1);
        struct jpeg_decompress_struct c={0};
        Error error;
        uint8_t *out=base+raw*3*1024*1024;
        int64_t start=now();
        ok=read_image(&c,&error,(uint8_t*)data+off,n,w,h,out,raw);
        jpeg_destroy_decompress(&c);
        int64_t end=now();
        if(!ok) break;
        stats[raw]=end-start;
        if(half) {
            crop(out,out+1024*1024,raw);
            stats[2+raw]=now()-end;
        }
    }
    (*env)->ReleaseByteArrayElements(env,src,data,JNI_ABORT);
    if(!ok) return JNI_FALSE;
    if(half) for(int i=0;i<480*320*3;i++) {
        int d=(int)base[1024*1024+i]-base[4*1024*1024+i];
        if(d<0) d=-d;
        stats[4]+=d!=0;
        if(d>stats[5]) stats[5]=d;
    }
    (*env)->SetLongArrayRegion(env,times,0,6,stats);
    return JNI_TRUE;
}

