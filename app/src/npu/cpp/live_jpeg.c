#define _GNU_SOURCE
#include <sched.h>
#include <jni.h>
#include <android/bitmap.h>

JNIEXPORT jboolean JNICALL
Java_com_mya1_transfer_ui_NativeJpeg_preferPrime(JNIEnv *env, jclass cls) {
    cpu_set_t allowed;
    if (sched_getaffinity(0, sizeof(allowed), &allowed)) return JNI_FALSE;
    if (!CPU_ISSET(6, &allowed) || !CPU_ISSET(7, &allowed)) return JNI_FALSE;
    CPU_ZERO(&allowed);
    CPU_SET(6, &allowed);
    CPU_SET(7, &allowed);
    return sched_setaffinity(0, sizeof(allowed), &allowed) == 0;
}

#ifdef MYA1_JPEG
#include <stdio.h>
#include <setjmp.h>
#include <jpeglib.h>

typedef struct {
    struct jpeg_error_mgr base;
    jmp_buf stop;
} LiveError;

static void reject_frame(j_common_ptr c) {
    longjmp(((LiveError *)c->err)->stop, 1);
}

// The caller owns the decompress struct, including across longjmp.
static int read_frame(j_decompress_ptr c, LiveError *error, const unsigned char *data, int length,
                      uint8_t *rgba, const AndroidBitmapInfo *out, int sample) {
    c->err=jpeg_std_error(&error->base);
    error->base.error_exit=reject_frame;
    if (setjmp(error->stop)) return 0;
    jpeg_create_decompress(c);
    jpeg_mem_src(c,data,length);
    if (jpeg_read_header(c,TRUE)!=JPEG_HEADER_OK ||
        c->image_width!=out->width*sample || c->image_height!=out->height*sample ||
        c->num_components!=3 || c->comps_in_scan!=3 || c->data_precision!=8 ||
        c->jpeg_color_space!=JCS_YCbCr || c->progressive_mode || c->arith_code ||
        c->restart_interval!=0) return 0;
    c->out_color_space=JCS_EXT_RGBA;
    c->scale_num=1;
    c->scale_denom=sample;
    if (!jpeg_start_decompress(c) || c->output_components!=4 ||
        c->output_width!=out->width || c->output_height!=out->height) return 0;
    while (c->output_scanline<c->output_height) {
        JSAMPROW row=rgba+(size_t)c->output_scanline*out->stride;
        if (!jpeg_read_scanlines(c,&row,1)) return 0;
    }
    return jpeg_finish_decompress(c) && error->base.num_warnings==0;
}
#endif

JNIEXPORT jboolean JNICALL
Java_com_mya1_transfer_ui_NativeJpeg_decode(JNIEnv *env,jclass cls,jbyteArray data,
                                            jint offset,jint length,jobject bitmap,jint sample) {
#ifdef MYA1_JPEG
    AndroidBitmapInfo out;
    void *pixels;
    if ((sample!=1 && sample!=2) || length<4 || offset<0 ||
        offset>(*env)->GetArrayLength(env,data)-length ||
        AndroidBitmap_getInfo(env,bitmap,&out) ||
        out.format!=ANDROID_BITMAP_FORMAT_RGBA_8888 || out.stride<out.width*4 ||
        out.width!=1024/sample || out.height!=680/sample ||
        AndroidBitmap_lockPixels(env,bitmap,&pixels)) return JNI_FALSE;
    jbyte *bytes=(*env)->GetByteArrayElements(env,data,NULL);
    int ok=0;
    if (bytes) {
        struct jpeg_decompress_struct decoder={0};
        LiveError error;
        ok=read_frame(&decoder,&error,(const unsigned char *)bytes+offset,length,pixels,&out,sample);
        jpeg_destroy_decompress(&decoder);
        (*env)->ReleaseByteArrayElements(env,data,bytes,JNI_ABORT);
    }
    AndroidBitmap_unlockPixels(env,bitmap);
    return ok ? JNI_TRUE : JNI_FALSE;
#else
    return JNI_FALSE;
#endif
}

JNIEXPORT jboolean JNICALL
Java_com_mya1_transfer_ui_NativeJpeg_available(JNIEnv *env, jclass cls) {
#ifdef MYA1_JPEG
    return JNI_TRUE;
#else
    return JNI_FALSE;
#endif
}
