/* Native preparation for 16 kHz microphone audio. GPL-3.0-or-later. */
#include "audio_prepare.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

int lv_audio_prepare(DpdfNet *net, float *audio, size_t count) {
    if (!count) return 0;
    double mean = 0;
    for (size_t i = 0; i < count; i++) mean += audio[i];
    mean /= (double)count;
    /* Second-order Butterworth, 100 Hz high-pass at 16 kHz. Reset per phrase. */
    const double k = 0.01963747777137697; /* tan(pi * 100 / 16000) */
    const double norm = 1.0 / (1.0 + 1.4142135623730951*k + k*k);
    const double b0 = norm, b1 = -2.0*norm, b2 = norm;
    const double a1 = 2.0*(k*k-1.0)*norm;
    const double a2 = (1.0-1.4142135623730951*k+k*k)*norm;
    double z1 = 0, z2 = 0;
    for (size_t i = 0; i < count; i++) {
        double x = audio[i]-mean;
        double y = b0*x+z1;
        z1 = b1*x-a1*y+z2; z2 = b2*x-a2*y;
        audio[i] = (float)y;
    }
    int enhanced = 0;
    if (net) {
        float *clean = malloc(count*sizeof *clean);
        if (clean) {
            enhanced = dpdfnet_enhance(net,audio,clean,count);
            /* Keep a quiet, time-aligned dry path (-16.5 dB). In apartment
             * recordings pure neural output can erase a distant syllable or
             * an utterance onset. Mix before gain, never double-denoise. */
            if (enhanced) for (size_t i = 0; i < count; i++)
                audio[i] = 0.85f*clean[i] + 0.15f*audio[i];
            free(clean);
        }
    }
    double power = 0;
    for (size_t i = 0; i < count; i++) power += (double)audio[i]*audio[i];
    double rms = sqrt(power/(double)count);
    /* -20 dBFS target, -12..+30 dB gain: same bounds as the existing pipeline. */
    float gain = (float)fmin(31.622776601683793, fmax(0.251188643150958, 0.1/fmax(rms,1e-6)));
    for (size_t i = 0; i < count; i++) audio[i] = tanhf(audio[i]*gain)*0.98f;
    return enhanced;
}
