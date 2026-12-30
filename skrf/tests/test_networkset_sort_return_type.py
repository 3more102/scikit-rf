import numpy as np
import pytest

from skrf import Frequency, Network
from skrf.networkSet import NetworkSet


def network(name, magnitude):
    return Network(name=name, frequency=Frequency(1, 2, 3, unit='ghz'),
                   s=np.full((3, 1, 1), magnitude, dtype=complex))


@pytest.mark.parametrize('reverse', [False, True])
def test_sort_out_of_place_preserves_networkset(reverse):
    first, second, third = (network('b', 0.1), network('a', 0.3), network('c', 0.3))
    source = NetworkSet([first, second, third], name='sweep')
    result = source.sort(key=lambda n: n.s.real[0, 0, 0], reverse=reverse, inplace=False)
    assert isinstance(result, NetworkSet)
    assert result.name == source.name
    assert result is not source
    expected = [second, third, first] if reverse else [first, second, third]
    assert all(a is b for a, b in zip(result, expected, strict=True))
    assert all(a is b for a, b in zip(source, [first, second, third], strict=True))
    np.testing.assert_allclose(result.mean_s.s, (0.1 + 0.3 + 0.3) / 3)


def test_empty_sort_out_of_place():
    source = NetworkSet([], name='empty')
    sorted_set = source.sort(inplace=False)
    assert isinstance(sorted_set, NetworkSet)
    assert len(sorted_set) == 0
    assert sorted_set.name == 'empty'
    assert source is not sorted_set


def test_sort_inplace_unchanged():
    first, second = network('b', 0.2), network('a', 0.1)
    source = NetworkSet([first, second], name='source')
    assert source.sort() is None
    assert source[0] is second and source[1] is first
    assert source.name == 'source'
