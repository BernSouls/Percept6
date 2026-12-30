"""The illuminant ranks pixels by linear-light BT.709 luminance."""

import numpy as np

from mechanisms.fixed_features.filters import illuminant_estimate


def test_illuminant_selects_linear_light_not_encoded_luma():
    # Encoded BT.601 ranks green ahead of red; linear BT.709 reverses them.
    image = np.array([[[255, 0, 0], [0, 145, 0]]], dtype=np.uint8)
    np.testing.assert_array_equal(illuminant_estimate(image, 0.5), [1, 0, 0])
