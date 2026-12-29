"""An empty NetworkSet is a valid result of parameter selection."""
import numpy as np

from skrf.frequency import Frequency
from skrf.network import Network
from skrf.networkSet import NetworkSet


def _network(value=1, params=None):
    return Network(frequency=Frequency(1, 2, 2, unit="GHz"),
                   s=np.zeros((2, 1, 1)), name=str(value), params=params)


def test_empty_networkset_has_no_params():
    assert not NetworkSet().has_params()


def test_empty_networkset_parameter_values():
    assert NetworkSet().params_values is None


def test_empty_networkset_parameter_types():
    assert NetworkSet().params_types is None


def test_empty_networkset_selection():
    assert len(NetworkSet().sel({"bias": 1})) == 0


def test_chained_selection_after_no_match():
    networks = NetworkSet([_network(1, {"bias": 1}), _network(2, {"bias": 2})])
    first = networks.sel({"bias": 3})
    assert len(first) == 0
    assert len(first.sel({"bias": 1})) == 0


def test_nonempty_controls():
    networks = NetworkSet([_network(1, {"bias": 1}), _network(2, {"bias": 2})])
    assert networks.has_params()
    assert networks.params_values == {"bias": [1, 2]}
    assert networks.params_types == {"bias": "int"}
    assert len(networks.sel({"bias": 1})) == 1
    assert len(networks.sel({"bias": 3})) == 0

    plain = NetworkSet([_network()])
    assert not plain.has_params()
    assert plain.params_values is None
    assert plain.params_types is None
