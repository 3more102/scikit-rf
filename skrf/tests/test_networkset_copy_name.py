import numpy as np

from skrf import Frequency, Network
from skrf.networkSet import NetworkSet


def test_copy_preserves_networkset_name_in_derived_networks():
    frequency = Frequency(1, 3, 3, "GHz")
    first = Network(frequency=frequency, s=np.full((3, 1, 1), 0.2))
    second = Network(frequency=frequency, s=np.full((3, 1, 1), 0.4))
    source = NetworkSet([first, second], name="sample group")
    copied = source.copy()
    assert copied.name == source.name
    assert copied.mean_s.name == source.mean_s.name == "sample group"
    np.testing.assert_allclose(copied.mean_s.s, 0.3)
    copied[0].s[0, 0, 0] = 0.8
    np.testing.assert_allclose(source.mean_s.s, 0.3)
