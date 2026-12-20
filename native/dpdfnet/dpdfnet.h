/* Native Ceva DPDFNet baseline, Apache-2.0. See README.md and LICENSE. */
#ifndef LV_DPDFNET_H
#define LV_DPDFNET_H
#include <stddef.h>
typedef struct DpdfNet DpdfNet;
DpdfNet *dpdfnet_create(void);
void dpdfnet_destroy(DpdfNet *net);
/* Independent 16 kHz utterance; resets all recurrent/overlap state, preserves
 * sample count, compensates the model delay, drains the last partial frame.
 * Input and output must not overlap. Returns 0 on invalid/nonfinite output. */
int dpdfnet_enhance(DpdfNet *net, const float *input, float *output, size_t count);
#endif
