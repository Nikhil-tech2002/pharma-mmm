import numpy as np
import pytest

from src.transforms import adstock, saturation


def test_adstock_no_decay_passes_through():
    x = np.array([1.0, 2.0, 3.0])
    np.testing.assert_allclose(adstock(x, decay=0.0), x)


def test_adstock_geometric_carryover():
    x = np.array([1.0, 1.0, 1.0])
    # a0 = 1, a1 = 1 + 0.5*1 = 1.5, a2 = 1 + 0.5*1.5 = 1.75
    np.testing.assert_allclose(adstock(x, decay=0.5), [1.0, 1.5, 1.75])


def test_adstock_full_decay_is_cumulative_sum():
    x = np.array([1.0, 2.0, 3.0])
    np.testing.assert_allclose(adstock(x, decay=1.0), np.cumsum(x))


def test_adstock_empty_input():
    assert adstock(np.array([]), decay=0.5).size == 0


def test_saturation_all_zero_input_is_zero():
    x = np.zeros(5)
    out = saturation(x, alpha=2.0, gamma=0.5)
    np.testing.assert_allclose(out, np.zeros(5))


def test_saturation_is_bounded_by_max():
    x = np.array([0.0, 10.0, 50.0, 100.0])
    out = saturation(x, alpha=2.0, gamma=0.5)
    assert np.all(out <= x.max() + 1e-6)


def test_saturation_is_monotonic_nondecreasing():
    x = np.linspace(0, 100, 20)
    out = saturation(x, alpha=2.0, gamma=0.5)
    assert np.all(np.diff(out) >= -1e-9)


def test_saturation_diminishing_returns():
    # doubling input should less-than-double output once past the half-saturation point
    x = np.array([80.0, 160.0])
    out = saturation(x, alpha=2.0, gamma=0.5)
    assert out[1] < 2 * out[0]
