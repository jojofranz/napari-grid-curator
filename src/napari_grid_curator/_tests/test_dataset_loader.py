import io
import pickle
import warnings

import numpy as np
import pandas as pd

from napari_grid_curator.dataset_loader import _load_pickle


def test_load_pickle_roundtrip_without_numpy_warnings():
    data = {'labels': np.arange(10, dtype=np.uint16),
            'df': pd.DataFrame({'label': [1, 2], 'area': [10.0, 20.0]})}
    buf = io.BytesIO(pickle.dumps(data))
    with warnings.catch_warnings():
        warnings.simplefilter('error', DeprecationWarning)
        out = _load_pickle(buf)
    np.testing.assert_array_equal(out['labels'], data['labels'])
    pd.testing.assert_frame_equal(out['df'], data['df'])


def test_load_pickle_maps_numpy_module_names():
    """Pickles from the 'other' NumPy major version reference numpy.core / numpy._core."""
    arr = np.arange(5)
    raw = pickle.dumps(arr, protocol=2)
    major2 = int(np.__version__.split('.')[0]) >= 2
    own, other = (b'numpy._core', b'numpy.core') if major2 else (b'numpy.core', b'numpy._core')
    assert own in raw
    foreign = raw.replace(own, other)
    with warnings.catch_warnings():
        warnings.simplefilter('error', DeprecationWarning)
        out = _load_pickle(io.BytesIO(foreign))
    np.testing.assert_array_equal(out, arr)
