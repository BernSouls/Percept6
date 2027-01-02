"""Speedup Step 2 parity: cv2 Gabor backend vs legacy scipy/FFT paths.

Reference below is the verbatim pre-Step-2 _conv2d + crop logic.
Tolerance: max abs diff < 1e-5 on every kernel incl. borders
(observed <= ~1e-6; direct-path kernels are bit-identical).
Generic _conv2d test kernels are unit-L2 like the real bank
(unnormalized kernels with |out|~43 differ by float32 ulp flips,
rel. ~3e-7 -- unavoidable across accumulation orders).
"""
import numpy as np
import pytest
from scipy.ndimage import convolve as nd_convolve
from scipy.signal import fftconvolve

import contracts._text as P
from fixed_features.filters import GaborBank, _conv2d, compute_responses


def _legacy_conv2d(img, kernel):
    if (kernel.shape[0] <= P.FFT_KERNEL_THRESHOLD
            and kernel.shape[1] <= P.FFT_KERNEL_THRESHOLD):
        return nd_convolve(img, kernel, mode="reflect").astype(np.float32)
    ph = int(kernel.shape[0]) // 2
    pw = int(kernel.shape[1]) // 2
    padded = np.pad(img, ((ph, ph), (pw, pw)), mode="symmetric")
    return fftconvolve(padded, kernel, mode="valid").astype(np.float32)


def _legacy_crop(k):
    _kh, _kw = k.shape
    _nzr = np.nonzero(np.any(k != 0.0, axis=1))[0]
    _nzc = np.nonzero(np.any(k != 0.0, axis=0))[0]
    if _nzr.size and _nzc.size:
        _r0, _r1 = int(_nzr[0]), int(_nzr[-1]) + 1
        _c0, _c1 = int(_nzc[0]), int(_nzc[-1]) + 1
        if (_r0 == _kh - _r1 and _c0 == _kw - _c1
                and (_r1 - _r0) % 2 == 1 and (_c1 - _c0) % 2 == 1):
            return k[_r0:_r1, _c0:_c1]
    return k


def _legacy_responses(bank, img):
    nt, nsf, nph = bank.kernels.shape[:3]
    h, w = img.shape
    simple = np.zeros((nt, nsf, nph, h, w), dtype=np.float32)
    for it in range(nt):
        for isf in range(nsf):
            for ip in range(nph):
                simple[it, isf, ip] = _legacy_conv2d(
                    img, _legacy_crop(bank.kernels[it, isf, ip]))
    return simple


@pytest.mark.parametrize("scale", [0.5, 1.0, 2.0])
def test_compute_responses_parity(scale):
    rng = np.random.RandomState(7)
    bank = GaborBank.build_default(scale=scale)
    for shape in [(61, 47), (228, 128)]:
        img = rng.rand(*shape).astype(np.float32)
        ref = _legacy_responses(bank, img)
        out = compute_responses(bank, img)
        assert out["simple"].shape == ref.shape
        diff = float(np.abs(out["simple"].astype(np.float64)
                            - ref.astype(np.float64)).max())
        assert diff < 1e-5, (scale, shape, diff)
        # derived quantities follow (same arithmetic downstream)
        assert float(np.abs(out["complex"]
                            - np.sqrt(ref[:, :, 0] ** 2
                                      + ref[:, :, 1] ** 2)).max()) < 1e-5


def test_conv2d_odd_even_and_dtypes():
    rng = np.random.RandomState(3)
    img32 = rng.rand(40, 50).astype(np.float32)
    img64 = img32.astype(np.float64)
    for kshape in [(5, 5), (25, 25), (39, 39), (57, 57), (10, 10),
                   (12, 7), (7, 12)]:
        k = rng.randn(*kshape).astype(np.float32)
        k /= np.linalg.norm(k)  # Gabor-contract: unit-L2 kernels
        for img in (img32, img64):
            ref = _legacy_conv2d(img, k)
            out = _conv2d(img, k)
            assert out.shape == ref.shape == img.shape
            assert float(np.abs(out.astype(np.float64)
                                - ref.astype(np.float64)).max()) < 1e-5


def test_sliced_bank_lazy_prep():
    # chain_flanks-style sliced bank: cropped prep must build lazily
    # and still match the legacy path.
    rng = np.random.RandomState(11)
    full = GaborBank.build_default(scale=0.5)
    bank = GaborBank(kernels=full.kernels[:, 1:4], theta=full.theta,
                     sf=full.sf)
    img = rng.rand(37, 41).astype(np.float32)
    ref = _legacy_responses(bank, img)
    out = compute_responses(bank, img)
    assert float(np.abs(out["simple"].astype(np.float64)
                        - ref.astype(np.float64)).max()) < 1e-5
    # second call reuses the cached prep, same result
    out2 = compute_responses(bank, img)
    assert np.array_equal(out["simple"], out2["simple"])
