import numpy as np
import pytest

from skrf import Frequency


@pytest.mark.parametrize(('samples', 'index'), [
    ([1, 2, 3, 4, 100], 3),
    ([1, 2, 3, 60, 100], 3),
    ([1, 2, 3, 4], 2),
    ([1, 2, 3], 1),
    ([1], 0),
    ([], 0),
])
def test_center_index_is_nearest_sample(samples, index):
    freq = Frequency.from_f(samples, unit='hz')
    assert freq.center_idx == index


def test_log_sweep_center_index():
    freq = Frequency(1, 1000, 9, 'hz', sweep_type='log')
    index = int(np.argmin(np.abs(freq.f - freq.center)))
    assert freq.center_idx == index
    freq.unit = 'ghz'
    assert freq.center_idx == index
