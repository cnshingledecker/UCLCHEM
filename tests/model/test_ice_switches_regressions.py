"""Regression tests for two bugs found while simulating a laboratory ice.

1. With ``desorb`` off (or ``chemdesorb``, which is not settable from Python), every Langmuir-Hinshelwood and Eley-Rideal rate
   constant was set to zero, so switching desorption off switched grain chemistry off.
2. The gas temperature was raised to ``lower_limit_gastemp`` (10 K) after every step even
   without heating, so a model started below 10 K did not stay there.
"""

import importlib.util

import numpy as np
import pytest

uclchem_imported = importlib.util.find_spec("uclchem") is not None
pytestmark = pytest.mark.skipif(not uclchem_imported, reason="uclchem not installed")

BASE = {"initialDens": 1e5, "initialTemp": 10.0, "finalTime": 1e3}


def _lh_rate_constants(extra: dict) -> np.ndarray:
    """Rate constants of all Langmuir-Hinshelwood reactions at the last time step."""
    import uclchem
    import uclchemwrap

    result = uclchem.functional.cloud(
        param_dict={**BASE, **extra},
        return_array=True,
        return_rate_constants=True,
        timepoints=500,
    )
    rate_constants = result[2]
    first, last = uclchemwrap.network.lhreacs
    physics = result[0]
    n_steps = int(np.count_nonzero(physics[:, 0, 0] > 0)) or 1  # rows actually written
    return rate_constants[n_steps - 1, 0, first - 1 : last]


def test_grain_reactions_survive_switching_desorption_off():
    reference = _lh_rate_constants({})
    without = _lh_rate_constants({"desorb": False})
    assert np.count_nonzero(reference) > 0
    # no chemical desorption: nothing is split off, so no rate constant can be smaller
    assert np.count_nonzero(without) >= np.count_nonzero(reference)
    assert np.all(without >= reference * (1.0 - 1e-12))


def test_temperature_below_ten_kelvin_is_kept():
    import uclchem

    model = uclchem.model.Cloud(param_dict={**BASE, "initialTemp": 5.0})
    physics, _ = model.get_dataframes(joined=False)
    assert len(physics) > 2
    np.testing.assert_allclose(physics["gasTemp"], 5.0)
    np.testing.assert_allclose(physics["dustTemp"], 5.0)
