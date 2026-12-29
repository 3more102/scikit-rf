import numpy as np
import pytest

import skrf as rf


@pytest.mark.parametrize(("unit", "scale"), [
    ("m", 1.0), ("cm", 1e-2), ("mm", 1e-3), ("UM", 1e-6),
    ("in", 0.0254), ("mil", 0.0000254),
])
def test_physical_distance_conversion_at_dc(unit, scale):
    # Physical units do not require phase velocity; gamma=0 at DC is valid.
    media = rf.media.DefinedGammaZ0(
        frequency=rf.Frequency.from_f([0], unit="Hz"), gamma=0j, z0=50,
    )
    np.testing.assert_allclose(media.to_meters(2.0, unit), 2.0 * scale)
    np.testing.assert_allclose(media.to_meters(np.array([0., 2., 3.]), unit),
                               np.array([0., 2., 3.]) * scale)
    s = media.line(2.0, unit).s
    np.testing.assert_allclose(s, [[[0, 1], [1, 0]]])


@pytest.mark.parametrize("frequency", [1e9, 2e9])
def test_electrical_units_remain_frequency_dependent(frequency):
    # A synthetic nondispersive medium with known propagation constant.
    beta = 2 * np.pi * frequency / 2e8
    media = rf.media.DefinedGammaZ0(
        frequency=rf.Frequency.from_f([frequency], unit="Hz"), gamma=1j * beta, z0=50,
    )
    np.testing.assert_allclose(media.to_meters(90, "deg"), np.pi / (2 * beta))
    np.testing.assert_allclose(media.to_meters(np.pi / 2, "rad"), np.pi / (2 * beta))


def test_time_units_keep_group_velocity_conversion():
    frequency = rf.Frequency.from_f([1e9, 2e9, 3e9], unit="Hz")
    velocity = 2e8
    media = rf.media.DefinedGammaZ0(frequency=frequency, gamma=2j * np.pi * frequency.f / velocity, z0=50)
    np.testing.assert_allclose(media.to_meters(1, "ns"), velocity * 1e-9)
