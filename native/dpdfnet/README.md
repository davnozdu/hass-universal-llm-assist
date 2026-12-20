# Native DPDFNet baseline

The Ceva DPDFNet 16 kHz baseline evaluated by
[fast-dpdfnet](https://github.com/suyash-singh101/fast-dpdfnet), compiled into the
existing `lvasr` executable. No ONNX Runtime, NumPy, SciPy, Python model package,
shared libraries or additional process is needed for neural cleaning. The
optional legacy spectral filter is unchanged and still uses HA's NumPy/SciPy.

This is a fixed-shape C implementation of the original FP32 baseline, **not**
the fast-dpdfnet Python runtime or its batched ONNX export. It does not claim
their batched throughput or their advertised CPU savings. The quality target is
the same upstream baseline; actual ASR accuracy needs apartment recordings.

## Build

Build-time dependencies only: `numpy`, `onnx`, a C99 compiler, and the existing
Rust/Zig toolchains used to build tinyasr. ONNX Runtime is used only by the
optional reference tests.

```sh
python3 tools/export_dpdfnet.py
./native/build.sh --host  # macOS/native test build
./native/build.sh         # static Linux x86_64 (no AVX) + aarch64
```

The exporter downloads the upstream baseline once and verifies SHA-256
`371d26182aff0e1e0d31354e24c81f79cd57458f5a7dd003fc10a7ebf64255e0`.
It specializes all 324 graph nodes, aliases reshapes/contiguous slices and
transposes constant matrices for SIMD dot products. The generated headers
and the development-only checkpoint stay in ignored `generated/`.

Weights (~8.6 MB) are read-only data in the executable. Each recognizer holds
~1.25 MB of neural workspace/state plus one temporary output array (64 kB per
second of audio); no per-frame heap allocation or inference thread pool.

## Audio and compatibility

- 16 kHz mono float32 internally, original s16le stdin protocol unchanged.
- `--clean=dpdfnet`: DC removal, 100 Hz high-pass, neural enhancement,
  a time-aligned blend (85% enhanced + 15% original), RMS gain
  (-20 dBFS target, -12..+30 dB bound), soft limiting. The quiet dry path
  helps retain distant syllables and utterance onsets.
- `--clean=gain`: same native preparation without neural enhancement.
- Without `--clean`, `lvasr` keeps its previous percentile normalization.
  This is used with the existing Python spectral filter.
- The neural state is reset between utterances. No shared mutable weights.
- Mixed-radix 320-point FFT, Vorbis analysis/synthesis window, 160-sample hop.
  Reflect padding and flushing compensate the original graph's **four-hop
  (640-sample) model delay**, plus the centered half-window. No lost final
  partial frame, and the original sample count is preserved.
- Allocation/inference failure retains filtered microphone audio with gain;
  the recognizer logs a warning and continues.

All processing is after Assist has collected the phrase. It cannot fix wake
word detection or words already clipped by the microphone/satellite, and is
not acoustic echo cancellation or dereverberation.

## Validation

```sh
DPDFNET_REFERENCE_MODEL=/path/to/baseline.onnx python3 -m pytest -q tests/test_dpdfnet.py
```

Tests compare FFTs with NumPy and complete recurrent output/state with the
independent upstream ONNX model, check whole-waveform delay compensation,
short/partial utterances, state isolation, silence and native gain/filtering.
Reference dependencies are **not shipped** with the integration.

## Attribution

Architecture and pretrained weights: Copyright Ceva, Inc., Apache-2.0.
[Upstream code](https://github.com/ceva-ip/DPDFNet),
[checkpoint](https://huggingface.co/Ceva-IP/DPDFNet/blob/main/onnx/baseline.onnx).
See `LICENSE`. The graph compiler and native implementation replace the model
interpreter with fixed-shape operations; they do not retrain or quantize weights.

Rika, Daniel; Sapir, Nino; Gus, Ido (2025).
*DPDFNet: Boosting DeepFilterNet2 via Dual-Path RNN.*
