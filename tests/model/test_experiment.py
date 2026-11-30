"""Tests of the helpers for laboratory ice experiments (``uclchem.experiment``)."""

import importlib.util

import numpy as np
import pytest

uclchem_imported = importlib.util.find_spec("uclchem") is not None
pytestmark = pytest.mark.skipif(not uclchem_imported, reason="uclchem not installed")

THICKNESS, DENSITY = 1.0e-5, 3.0e22  # cm, molecules cm-3


@pytest.fixture(scope="module")
def experiment():
    from uclchem import experiment

    return experiment


@pytest.fixture(scope="module")
def names():
    from uclchem.utils import get_species

    return list(get_species())


def test_monolayers(experiment):
    assert experiment.monolayers(1e-4, 5.7e22, 6.55e14) == pytest.approx(8702.29, rel=1e-5)
    # default site density is the one compiled into UCLCHEM
    assert experiment.monolayers(1e-4, 1.5e15 * 1e4) == pytest.approx(1.0)


def test_abundance_per_monolayer_matches_fortran(experiment):
    """One monolayer is NUM_SITES_PER_GRAIN / GAS_DUST_DENSITY_RATIO as the Fortran has them."""
    import uclchemwrap

    surface = uclchemwrap.surfacereactions
    expected = float(surface.num_sites_per_grain) / float(surface.gas_dust_density_ratio)
    assert experiment.abundance_per_monolayer() == pytest.approx(expected, rel=1e-12)
    # twice the dust (half the gas-to-dust ratio) holds a monolayer in twice the abundance
    assert experiment.abundance_per_monolayer(50.0) == pytest.approx(2 * expected, rel=1e-12)


def test_slab_has_the_right_number_of_layers(experiment, names):
    start = experiment.ice_slab({"H2O": 1.0}, THICKNESS, DENSITY)
    per_layer = experiment.abundance_per_monolayer()
    layers = experiment.monolayers(THICKNESS, DENSITY)
    assert start[names.index("#H2O")] == pytest.approx(2.0 * per_layer)
    assert start[names.index("@H2O")] == pytest.approx((layers - 2.0) * per_layer)
    assert start[names.index("SURFACE")] == start[names.index("#H2O")]
    assert start[names.index("BULK")] == start[names.index("@H2O")]
    assert start[names.index("H2")] == 0.5
    others = [i for i, n in enumerate(names) if n not in {"#H2O", "@H2O", "SURFACE", "BULK", "H2"}]
    assert not np.any(start[others])


def test_mixture_is_normalised_and_uniform(experiment, names):
    start = experiment.ice_slab({"H2O": 10, "CO": 1, "CO2": 1}, THICKNESS, DENSITY, surface_layers=4.0)
    per_layer = experiment.abundance_per_monolayer()
    surface = {s: start[names.index("#" + s)] for s in ("H2O", "CO", "CO2")}
    bulk = {s: start[names.index("@" + s)] for s in ("H2O", "CO", "CO2")}
    assert sum(surface.values()) == pytest.approx(4.0 * per_layer)
    assert sum(surface.values()) == pytest.approx(start[names.index("SURFACE")])
    assert sum(bulk.values()) == pytest.approx(start[names.index("BULK")])
    for phase in (surface, bulk):
        assert phase["H2O"] / phase["CO"] == pytest.approx(10.0)
        assert phase["CO"] == pytest.approx(phase["CO2"])


@pytest.mark.parametrize(
    "composition, thickness",
    [({}, THICKNESS), ({"H2O": 0.0}, THICKNESS), ({"H2O": 1, "CO": -1}, THICKNESS), ({"XYZ": 1}, THICKNESS), ({"H2O": 1}, 1e-9)],
)
def test_slab_rejects_bad_input(experiment, composition, thickness):
    with pytest.raises(ValueError):
        experiment.ice_slab(composition, thickness, DENSITY)


def test_irradiation_parameters(experiment):
    params = experiment.irradiation_parameters(5.0, ion_flux=1e11, fluence=2e16)
    assert params["finalTime"] * experiment.seconds_per_year() == pytest.approx(2e5)
    assert params["ionflux"] == 1e11
    assert params["initialTemp"] == 5.0
    assert (params["freezeFactor"], params["zeta"], params["radfield"]) == (0.0, 0.0, 0.0)
    assert params["desorb"] is False and params["freefall"] is False

    by_duration = experiment.irradiation_parameters(5.0, duration=2e5)
    assert by_duration["finalTime"] == pytest.approx(params["finalTime"])
    assert by_duration["ionflux"] == 0.0

    overridden = experiment.irradiation_parameters(5.0, duration=1.0, desorb=True, nondiffusivebulk=True)
    assert overridden["desorb"] is True and overridden["nondiffusivebulk"] is True


@pytest.mark.parametrize(
    "kwargs", [{}, {"fluence": 1e15, "duration": 10.0, "ion_flux": 1e11}, {"fluence": 1e15}]
)
def test_irradiation_parameters_reject_bad_input(experiment, kwargs):
    with pytest.raises(ValueError):
        experiment.irradiation_parameters(10.0, **kwargs)


def test_slab_runs_and_stays_a_slab(experiment, names):
    """An unirradiated water slab at 10 K does nothing, and the model accepts the set-up."""
    import uclchem

    start = experiment.ice_slab({"H2O": 1.0}, THICKNESS, DENSITY)
    params = experiment.irradiation_parameters(10.0, duration=1.0e4)
    model = uclchem.model.Cloud(param_dict=params, starting_chemistry=start)
    model.check_error()
    physics, chemistry = model.get_dataframes(joined=False)
    assert len(physics) > 2
    np.testing.assert_allclose(physics["gasTemp"], 10.0)
    for column in ("#H2O", "@H2O", "SURFACE", "BULK"):
        np.testing.assert_allclose(chemistry[column], start[names.index(column)], rtol=1e-6)
