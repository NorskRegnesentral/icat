__author__      = "Anders U. Waldeland"
__copyright__   = "Copyright 2025, Norsk Regnesentral"

import numpy as np


def downsample_to_N(array, N, random=False):
    """Return ``array`` limited to ``N`` elements.

    If ``random`` is ``False`` (default), the function keeps every
    ``len(array) // N``\-th element to obtain approximately ``N`` samples.
    When ``random`` is ``True``, ``N`` unique elements are selected at
    random. The returned object matches the input type (list or NumPy array).
    """

    if len(array) <= N:
        return array

    input_was_list = type(array) == list

    array = np.array(array)

    if not random:
        ds = len(array) // N
        array = array[::ds]
    else:
        array = np.random.choice(array, size=N, replace=False)

    if input_was_list:
        array = array.tolist()

    return array
