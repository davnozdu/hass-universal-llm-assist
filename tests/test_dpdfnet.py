"""Numerical and utterance regressions for the bundled native denoiser.

Generated headers are needed (tools/export_dpdfnet.py); reference checks also
need onnxruntime and DPDFNET_REFERENCE_MODEL. Neither is needed by the plugin.
"""
import ctypes
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
PTR = ctypes.POINTER(ctypes.c_float)


def pointer(a):
    assert a.dtype == np.float32 and a.flags.c_contiguous
    return a.ctypes.data_as(PTR)


@pytest.fixture(scope="module")
def native(tmp_path_factory):
    if not shutil.which("cc") or not (ROOT / 'native/dpdfnet/generated/dpdfnet_graph.h').is_file():
        pytest.skip("C compiler or generated DPDFNet model missing")
    library = tmp_path_factory.mktemp('dpdfnet') / 'dpdfnet.so'
    subprocess.run(['cc','-O3','-std=c99','-Wall','-Wextra','-DDPDFNET_TEST',
                    '-shared','-fPIC',str(ROOT/'native/dpdfnet/dpdfnet.c'),
                    str(ROOT/'native/audio_prepare.c'),'-lm','-o',str(library)],check=True)
    lib = ctypes.CDLL(str(library))
    lib.dpdfnet_create.restype = ctypes.c_void_p
    lib.dpdfnet_destroy.argtypes = [ctypes.c_void_p]
    lib.dpdfnet_enhance.argtypes = [ctypes.c_void_p,PTR,PTR,ctypes.c_size_t]
    lib.dpdfnet_test_fft.argtypes = [ctypes.c_void_p,PTR,PTR,PTR,PTR,ctypes.c_int]
    lib.dpdfnet_test_frame.argtypes = [ctypes.c_void_p,PTR,PTR,PTR,PTR]
    lib.dpdfnet_test_initial.argtypes = [PTR]
    lib.lv_audio_prepare.argtypes = [ctypes.c_void_p,PTR,ctypes.c_size_t]
    return lib


@pytest.fixture
def net(native):
    context = native.dpdfnet_create()
    assert context
    yield context
    native.dpdfnet_destroy(context)


@pytest.fixture(scope="module")
def reference():
    path = os.environ.get('DPDFNET_REFERENCE_MODEL')
    if not path or not Path(path).is_file():
        pytest.skip('DPDFNET_REFERENCE_MODEL not set')
    ort = pytest.importorskip('onnxruntime')
    so = ort.SessionOptions(); so.intra_op_num_threads = 1
    return ort.InferenceSession(path,so,providers=['CPUExecutionProvider'])


def initial(reference):
    meta = reference.get_modelmeta().custom_metadata_map
    state = np.zeros(int(meta['state_size']),dtype=np.float32)
    erb = np.fromstring(meta['erb_norm_init'],sep=',',dtype=np.float32)
    spec = np.fromstring(meta['spec_norm_init'],sep=',',dtype=np.float32)
    state[:len(erb)] = erb; state[len(erb):len(erb)+len(spec)] = spec
    return state


def enhance(native,net,x):
    y = np.full(x.shape,np.nan,dtype=np.float32)
    assert native.dpdfnet_enhance(net,pointer(x),pointer(y),x.size)==1
    return y


@pytest.mark.parametrize('inverse',[False,True])
def test_fft_matches_numpy(native,net,inverse):
    rng=np.random.default_rng(814)
    real=rng.normal(size=320).astype(np.float32)
    imag=rng.normal(size=320).astype(np.float32)
    outr=np.zeros_like(real);outi=np.zeros_like(real)
    native.dpdfnet_test_fft(net,pointer(real),pointer(imag),pointer(outr),pointer(outi),int(inverse))
    expected=(np.fft.ifft if inverse else np.fft.fft)(real+1j*imag)
    np.testing.assert_allclose(outr+1j*outi,expected,rtol=3e-5,atol=2e-5)


def test_full_recurrent_graph_matches_upstream(native,net,reference):
    rng=np.random.default_rng(915)
    state=initial(reference); native_state=np.zeros_like(state)
    native.dpdfnet_test_initial(pointer(native_state))
    np.testing.assert_array_equal(native_state,state)
    for i in range(120):
        # Silence, quiet/distant input and ordinary/loud microphone spectra.
        spec=(rng.normal(size=(1,1,161,2)) * (0 if i<5 else [0.001,0.1,4,30][i%4])).astype(np.float32)
        out=np.zeros_like(spec);nxt=np.zeros_like(state)
        native.dpdfnet_test_frame(net,pointer(spec),pointer(native_state),pointer(out),pointer(nxt))
        expected,state=reference.run(None,{'spec':spec,'state_in':state})
        np.testing.assert_allclose(out,expected,rtol=3e-4,atol=2e-5)
        np.testing.assert_allclose(nxt,state,rtol=3e-4,atol=3e-5)
        native_state=nxt


def reference_waveform(reference,x):
    # Independent NumPy STFT/ISTFT around the upstream ONNX model, centered
    # reflection and overlap-add. Original model delay is four 160-sample hops.
    hop=160; fft=320; delay=640
    frames=(x.size+hop-1)//hop+5
    idx=np.arange(fft)
    window=np.sin(0.5*np.pi*np.sin(np.pi*(idx+0.5)/fft)**2).astype(np.float32)
    padded=np.pad(x,(hop,frames*hop+fft),mode='reflect')
    state=initial(reference)
    out=np.zeros((frames-1)*hop+fft,dtype=np.float32)
    for frame in range(frames):
        spectrum=np.fft.rfft(padded[frame*hop:frame*hop+fft]*window)
        spec=np.stack([spectrum.real,spectrum.imag],axis=-1).astype(np.float32)[None,None]
        clean,state=reference.run(None,{'spec':spec,'state_in':state})
        complex_spec=clean[0,0,:,0]+1j*clean[0,0,:,1]
        out[frame*hop:frame*hop+fft]+=np.fft.irfft(complex_spec,n=fft).astype(np.float32)*window
    return out[hop+delay:hop+delay+x.size]


@pytest.mark.parametrize('count',[1,159,160,161,2003,16001])
def test_whole_utterance_matches_reference_and_keeps_tail(native,net,reference,count):
    rng=np.random.default_rng(123)
    x=(rng.normal(size=count)*0.07).astype(np.float32)
    # Check boundaries as well as a non-hop-aligned phrase ending.
    x[0]=0.5;x[-1]=-0.5
    actual=enhance(native,net,x)
    expected=reference_waveform(reference,x)
    assert actual.size==count and np.isfinite(actual).all()
    np.testing.assert_allclose(actual,expected,rtol=5e-4,atol=2e-6)


def test_state_does_not_leak_between_utterances(native,net):
    rng=np.random.default_rng(44)
    x=(rng.normal(size=4001)*0.1).astype(np.float32)
    first=enhance(native,net,x)
    enhance(native,net,x[::-1].copy()*3)
    np.testing.assert_array_equal(enhance(native,net,x),first)
    silence=enhance(native,net,np.zeros(3001,dtype=np.float32))
    np.testing.assert_array_equal(silence,0)


def test_empty_and_invalid_input(native,net):
    x=np.zeros(0,dtype=np.float32)
    assert enhance(native,net,x).size==0
    invalid=np.array([0,np.nan,1],dtype=np.float32);out=np.zeros_like(invalid)
    assert native.dpdfnet_enhance(net,pointer(invalid),pointer(out),invalid.size)==0
    assert native.dpdfnet_enhance(net,pointer(out),pointer(out),out.size)==0


def test_native_gain_retains_far_speech_and_matches_existing_filter(native):
    from scipy.signal import butter,sosfilt
    t=np.arange(16001)/16000
    x=(0.006*np.sin(2*np.pi*440*t)+0.03*np.sin(2*np.pi*50*t)+0.05).astype(np.float32)
    filtered=sosfilt(butter(2,100/8000,btype='highpass',output='sos'),x-x.mean()).astype(np.float32)
    rms=np.sqrt(np.mean(filtered.astype(np.float64)**2))
    gain=np.clip(0.1/max(rms,1e-6),10**(-12/20),10**(30/20))
    expected=np.tanh(filtered*np.float32(gain))*np.float32(0.98)
    actual=x.copy();assert native.lv_audio_prepare(None,pointer(actual),actual.size)==0
    np.testing.assert_allclose(actual,expected,rtol=1e-4,atol=3e-6)
    assert 0.06<float(np.sqrt(np.mean(actual**2)))<0.11
    assert float(np.max(np.abs(actual)))<1


def test_no_python_runtime_dependencies_declared():
    import json
    manifest=json.loads((ROOT/'custom_components/universal_llm_assist/manifest.json').read_text())
    assert manifest['requirements']==[]
