# Frankot-Chellappa surface integration algorithm.
#
# Original authors: Walan Grizolli (UChicago Argonne, LLC)
# Original source: TomoPy / wavepy project
# License: BSD 3-Clause (see THIRD_PARTY_LICENSES.txt for the full text)
#
# This file is vendored because the algorithm has no standalone PyPI package.
# Only the functions used by this bridge are retained.

from __future__ import (absolute_import, division, print_function,
                        unicode_literals)

import numpy as np

__all__ = ['frankotchellappa']


def frankotchellappa(del_f_del_x, del_f_del_y, reflec_pad=True):
    """Integrate a 2D gradient field using the Frankot-Chellappa algorithm.

    Uses FFT to find the integrable gradient field that best fits the data.

    Parameters
    ----------
    del_f_del_x, del_f_del_y : ndarray
        2-dimensional gradient data.
    reflec_pad : bool
        Pad the gradient field via reflection to reduce edge discontinuities.

    Returns
    -------
    ndarray
        Integrated surface (complex; use ``np.real(result)``).
    """
    from numpy.fft import fft2, ifft2, fftfreq

    if reflec_pad:
        del_f_del_x, del_f_del_y = _reflec_pad_grad_fields(del_f_del_x,
                                                            del_f_del_y)

    NN, MM = del_f_del_x.shape
    wx, wy = np.meshgrid(fftfreq(MM) * 2 * np.pi,
                         fftfreq(NN) * 2 * np.pi, indexing='xy')

    numerator = -1j * wx * fft2(del_f_del_x) - 1j * wy * fft2(del_f_del_y)
    denominator = (wx) ** 2 + (wy) ** 2 + np.finfo(float).eps

    res = ifft2(numerator / denominator)
    res -= np.mean(np.real(res))

    if reflec_pad:
        return _one_forth_of_array(res)
    else:
        return res


def _reflec_pad_grad_fields(del_func_x, del_func_y):
    """Pad gradient fields via reflection to avoid edge discontinuities."""
    del_func_x_c1 = np.concatenate((del_func_x,
                                    del_func_x[::-1, :]), axis=0)
    del_func_x_c2 = np.concatenate((-del_func_x[:, ::-1],
                                    -del_func_x[::-1, ::-1]), axis=0)
    del_func_x = np.concatenate((del_func_x_c1, del_func_x_c2), axis=1)

    del_func_y_c1 = np.concatenate((del_func_y,
                                    -del_func_y[::-1, :]), axis=0)
    del_func_y_c2 = np.concatenate((del_func_y[:, ::-1],
                                    -del_func_y[::-1, ::-1]), axis=0)
    del_func_y = np.concatenate((del_func_y_c1, del_func_y_c2), axis=1)

    return del_func_x, del_func_y


def _one_forth_of_array(array):
    """Return the top-left quarter (undo reflection padding)."""
    array, _ = np.array_split(array, 2, axis=0)
    return np.array_split(array, 2, axis=1)[0]
