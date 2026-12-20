/* Fixed-shape C99 inference for Ceva DPDFNet baseline (Apache-2.0).
 * No model interpreter, external libraries, services, threads or per-frame malloc.
 * The weights and graph are generated only at build time. */
#include "dpdfnet.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define DP_PI 3.14159265358979323846
#define DP_N 320
#define DP_HOP 160
/* The upstream graph delays the spectrum twice by two hops: mask + DF. */
#define DP_DELAY (4 * DP_HOP)

static float dp_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

/* Matrices arrive transposed at build time: contiguous dot products, including
 * all five GRUs. Clang may reassociate only this reduction for SIMD; no global
 * fast-math, so finiteness checks and nonlinearities keep their semantics. */
static void dp_matmul(const float *x, const float *w, const float *bias, float *out,
                      int batch, int rows, int inner, int cols, int batched_weights) {
#if defined(__clang__)
#pragma clang fp reassociate(on)
#endif
    for (int b = 0; b < batch; b++) {
        const float *wb = w + (batched_weights ? b * inner * cols : 0);
        for (int r = 0; r < rows; r++) {
            const float *row = x + (b * rows + r) * inner;
            for (int c = 0; c < cols; c++) {
                const float *wc = wb + c * inner;
                float sum = 0.0f;
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
                for (int k = 0; k < inner; k++) sum += row[k] * wc[k];
                out[(b * rows + r) * cols + c] = sum + (bias ? bias[c] : 0.0f);
            }
        }
    }
}

static void dp_conv(const float *x, const float *w, const float *bias, float *out,
                    int ic, int it, int width, int oc, int ot, int ow, int groups,
                    int kt, int kf, int st, int sf, int pt, int pf) {
    const int ipg = ic / groups, opg = oc / groups;
    /* Pointwise projections dominate the convolution cost. Process frequency
     * contiguously, so even SSE-only CPUs and ARM NEON vectorize this loop. */
    if (kt == 1 && kf == 1 && st == 1 && sf == 1 && pt == 0 && pf == 0) {
        int span = ot * ow;
        for (int o = 0; o < oc; o++) {
            float *dst = out + o * span;
            for (int p = 0; p < span; p++) dst[p] = bias ? bias[o] : 0.0f;
            for (int c = 0; c < ipg; c++) {
                const float *src = x + ((o / opg) * ipg + c) * it * width;
                float weight = w[o * ipg + c];
                for (int p = 0; p < span; p++) dst[p] += src[p] * weight;
            }
        }
        return;
    }
    for (int o = 0; o < oc; o++) for (int t = 0; t < ot; t++) for (int f = 0; f < ow; f++) {
        float sum = bias ? bias[o] : 0.0f;
        for (int c = 0; c < ipg; c++) for (int a = 0; a < kt; a++) {
            int ti = t * st + a - pt;
            if (ti < 0 || ti >= it) continue;
            for (int k = 0; k < kf; k++) {
                int fi = f * sf + k - pf;
                if (fi >= 0 && fi < width)
                    sum += x[(((o / opg) * ipg + c) * it + ti) * width + fi]
                         * w[((o * ipg + c) * kt + a) * kf + k];
            }
        }
        out[(o * ot + t) * ow + f] = sum;
    }
}

#include "generated/dpdfnet_weights.h"
#include "generated/dpdfnet_graph.h"

struct DpdfNet {
    float work[DP_WORK];
    float state[2][DP_STATE];
    float window[DP_N], cosine[DP_N], sine[DP_N];
    unsigned char reverse[64];
};

DpdfNet *dpdfnet_create(void) {
    DpdfNet *net = calloc(1, sizeof *net);
    if (!net) return NULL;
    for (int k = 0; k < DP_N; k++) {
        double angle = 2.0 * DP_PI * k / DP_N;
        net->cosine[k] = (float)cos(angle);
        net->sine[k] = (float)sin(angle);
        double s = sin(DP_PI * (k + 0.5) / DP_N);
        net->window[k] = (float)sin(0.5 * DP_PI * s * s);
    }
    for (int k = 0; k < 64; k++) {
        unsigned v = (unsigned)k, r = 0;
        for (int j = 0; j < 6; j++) { r = (r << 1) | (v & 1); v >>= 1; }
        net->reverse[k] = (unsigned char)r;
    }
    return net;
}

void dpdfnet_destroy(DpdfNet *net) { free(net); }

/* 320 = 5 * 64. Five radix-2 FFTs followed by a five-way butterfly.
 * The same plan handles FFT and IFFT; no expensive trig calls in the hot path. */
static void dp_fft(const DpdfNet *net, const float *inr, const float *ini,
                    float *outr, float *outi, int inverse) {
    float re[5][64], im[5][64];
    const float sign = inverse ? 1.0f : -1.0f;
    for (int r = 0; r < 5; r++) {
        for (int j = 0; j < 64; j++) {
            re[r][net->reverse[j]] = inr[5*j+r];
            im[r][net->reverse[j]] = ini ? ini[5*j+r] : 0.0f;
        }
        for (int size = 2; size <= 64; size *= 2) {
            int half = size / 2;
            for (int j = 0; j < 64; j += size) for (int k = 0; k < half; k++) {
                int tw = k * (DP_N / size), left = j+k, right = left+half;
                float cr = net->cosine[tw], ci = sign * net->sine[tw];
                float tr = re[r][right]*cr - im[r][right]*ci;
                float ti = re[r][right]*ci + im[r][right]*cr;
                re[r][right] = re[r][left]-tr; im[r][right] = im[r][left]-ti;
                re[r][left] += tr; im[r][left] += ti;
            }
        }
    }
    for (int k = 0; k < DP_N; k++) {
        float sr = 0.0f, si = 0.0f;
        for (int r = 0; r < 5; r++) {
            int tw = (k*r)%DP_N, j = k%64;
            float cr = net->cosine[tw], ci = sign*net->sine[tw];
            sr += re[r][j]*cr - im[r][j]*ci;
            si += re[r][j]*ci + im[r][j]*cr;
        }
        outr[k] = inverse ? sr/DP_N : sr;
        outi[k] = inverse ? si/DP_N : si;
    }
}

static size_t dp_reflect(long index, size_t count) {
    if (count < 2) return 0;
    long period = 2*(long)(count-1);
    index %= period;
    if (index < 0) index += period;
    return (size_t)(index < (long)count ? index : period-index);
}

int dpdfnet_enhance(DpdfNet *net, const float *input, float *output, size_t count) {
    if (!net || !input || !output || input == output || count > 16000u*120u) return 0;
    if (!count) return 1;
    for (size_t i = 0; i < count; i++) if (!isfinite(input[i])) return 0;
    memcpy(net->state[0], dp_initial, sizeof dp_initial);
    float tail[DP_HOP] = {0};
    float time[DP_N], real[DP_N], imag[DP_N], spec[322], clean[322];
    float tr[DP_N], ti[DP_N];
    /* Reflection centering plus four future frames drains both model buffers.
     * Drop the left half-window and the exact 640-sample model delay. */
    size_t frames = (count + DP_HOP - 1)/DP_HOP + 5;
    for (size_t frame = 0; frame < frames; frame++) {
        for (int i = 0; i < DP_N; i++) {
            long pos = (long)(frame*DP_HOP) + i - DP_HOP;
            time[i] = input[dp_reflect(pos,count)] * net->window[i];
        }
        dp_fft(net,time,NULL,real,imag,0);
        for (int k = 0; k <= DP_N/2; k++) { spec[2*k]=real[k]; spec[2*k+1]=imag[k]; }
        dp_frame(net->work,spec,net->state[frame%2],clean,net->state[(frame+1)%2]);
        for (int k = 0; k <= DP_N/2; k++) { real[k]=clean[2*k]; imag[k]=clean[2*k+1]; }
        imag[0]=imag[DP_N/2]=0.0f;
        for (int k = DP_N/2+1; k < DP_N; k++) { real[k]=real[DP_N-k]; imag[k]=-imag[DP_N-k]; }
        dp_fft(net,real,imag,tr,ti,1);
        for (int i = 0; i < DP_HOP; i++) {
            float value = tail[i]+tr[i]*net->window[i];
            tail[i] = tr[i+DP_HOP]*net->window[i+DP_HOP];
            long dest = (long)(frame*DP_HOP)+i-DP_HOP-DP_DELAY;
            if (dest >= 0 && (size_t)dest < count) {
                if (!isfinite(value)) return 0;
                output[dest] = value;
            }
        }
    }
    return 1;
}

#ifdef DPDFNET_TEST
/* Test-only entry points to compare the entire recurrent graph and FFT with
 * independent ONNX/NumPy references, without speech recognition or HA. */
void dpdfnet_test_frame(DpdfNet *net,const float *spec,const float *state,float *clean,float *next) {
    dp_frame(net->work,spec,state,clean,next);
}
void dpdfnet_test_initial(float *state) { memcpy(state,dp_initial,sizeof dp_initial); }
void dpdfnet_test_fft(DpdfNet *net,const float *inr,const float *ini,float *outr,float *outi,int inverse) {
    dp_fft(net,inr,ini,outr,outi,inverse);
}
#endif
