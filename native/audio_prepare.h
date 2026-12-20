/* Native microphone preparation. GPL-3.0-or-later. */
#ifndef LV_AUDIO_PREPARE_H
#define LV_AUDIO_PREPARE_H
#include "dpdfnet/dpdfnet.h"
/* Remove DC/hum, optionally denoise, then normalize RMS with a soft limiter.
 * Returns 1 if neural enhancement succeeded, otherwise keeps the filtered audio.
 * A NULL denoiser selects gain only. */
int lv_audio_prepare(DpdfNet *net, float *audio, size_t count);
#endif
