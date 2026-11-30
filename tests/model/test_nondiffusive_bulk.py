"""Tests of the non-diffusive bulk rate and of the reaction-barrier tunnelling switch.

The Fortran routines are called directly through ``uclchemwrap`` after a short model has
been run in-process (``run_type="external"``), which fills the frequency arrays.

Non-diffusive rate (Shingledecker et al. 2019, ApJ 876, 140): for a bulk reaction of a
species listed in ``nonDiffusiveSpecies``, the hopping rates of the reactants are replaced
by their vibrational frequencies and nothing competes with reaction,

    k = alpha * exp(-reacProb) * (nu_1 + nu_2) * GAS_DUST_DENSITY_RATIO / NUM_SITES_PER_GRAIN

halved when the two reactants are identical.
"""

import importlib.util

import numpy as np
import pytest

uclchem_imported = importlib.util.find_spec("uclchem") is not None
pytestmark = pytest.mark.skipif(not uclchem_imported, reason="uclchem not installed")

TEMPERATURE = 10.0


def _set_switches(wrap, bulk: bool, species: str, tunnelling: bool = True) -> None:
    params = wrap.defaultparameters
    params.nondiffusivebulk = bulk
    params.nondiffusivespecies = species.ljust(256)
    params.reactionbarriertunneling = tunnelling


@pytest.fixture(scope="module")
def fortran():
    """Run a short cloud model in this process and hand back the Fortran modules."""
    import uclchem
    import uclchemwrap as wrap

    model = uclchem.model.Cloud(
        param_dict={"initialDens": 1e4, "initialTemp": TEMPERATURE, "finalTime": 1e2},
        run_type="external",
    )
    model.run()
    yield wrap
    _set_switches(wrap, bulk=False, species="")


@pytest.fixture
def lh(fortran):
    """Reactant names, ice-list positions and indices of all Langmuir-Hinshelwood reactions."""
    net = fortran.network
    names = [bytes(name).decode().strip() for name in net.specname]
    ice = list(net.icelist)
    reactions = []
    for j in range(net.lhreacs[0], net.lhreacs[1] + 1):
        r1, r2 = net.re1[j - 1], net.re2[j - 1]
        reactions.append(
            {
                "index": j,
                "names": (names[r1 - 1], names[r2 - 1]),
                "ice": (ice.index(r1) + 1, ice.index(r2) + 1),
                "identical": r1 == r2,
            }
        )
    _set_switches(fortran, bulk=False, species="")
    yield reactions
    _set_switches(fortran, bulk=False, species="")


def _rates(fortran, reactions) -> np.ndarray:
    rate = fortran.surfacereactions.diffusionreactionrate
    return np.array([rate(r["index"], TEMPERATURE) for r in reactions])


def _selected(fortran, reactions) -> list[bool]:
    flag = fortran.surfacereactions.isnondiffusivereaction
    return [bool(flag(r["index"])) for r in reactions]


def _is_bulk_reaction_of(reaction, species: set[str]) -> bool:
    name1, name2 = reaction["names"]
    return name1.startswith("@") and bool({name1[1:], name2[1:]} & species)


def test_off_by_default(fortran, lh):
    assert not fortran.defaultparameters.nondiffusivebulk
    assert not any(_selected(fortran, lh))


def test_species_list_without_switch_changes_nothing(fortran, lh):
    before = _rates(fortran, lh)
    _set_switches(fortran, bulk=False, species="H,O")
    assert not any(_selected(fortran, lh))
    np.testing.assert_array_equal(_rates(fortran, lh), before)


@pytest.mark.parametrize("species", [{"H"}, {"O"}, {"OH"}, {"H", "OH"}])
def test_selects_bulk_reactions_of_listed_species_only(fortran, lh, species):
    _set_switches(fortran, bulk=True, species=",".join(sorted(species)))
    expected = [_is_bulk_reaction_of(r, species) for r in lh]
    assert any(expected), "the network should have bulk reactions of these species"
    assert _selected(fortran, lh) == expected


def test_species_names_match_exactly(fortran, lh):
    """'H' must not select reactions of H2, OH, CH3 ...; surface reactions are never selected."""
    _set_switches(fortran, bulk=True, species="H")
    for reaction, selected in zip(lh, _selected(fortran, lh), strict=True):
        if selected:
            assert "@H" in reaction["names"]
        if reaction["names"][0].startswith("#"):
            assert not selected


def test_rate_is_sum_of_frequencies(fortran, lh):
    species = {"H", "O", "OH"}
    _set_switches(fortran, bulk=True, species=",".join(sorted(species)))
    net, surf = fortran.network, fortran.surfacereactions
    scale = surf.gas_dust_density_ratio / surf.num_sites_per_grain
    checked = identical = 0
    for reaction in lh:
        if not _is_bulk_reaction_of(reaction, species):
            continue
        j, (i1, i2) = reaction["index"], reaction["ice"]
        expected = (
            net.alpha[j - 1]
            * np.exp(-surf.reacprob(j, i1, i2, TEMPERATURE))
            * (surf.vdiff[i1 - 1] + surf.vdiff[i2 - 1])
            * scale
        )
        if reaction["identical"]:
            expected *= 0.5
            identical += 1
        assert surf.diffusionreactionrate(j, TEMPERATURE) == pytest.approx(expected, rel=1e-12)
        checked += 1
    assert checked > 10
    assert identical >= 1, "expected at least one reaction between identical species"


def test_other_reactions_keep_their_rate(fortran, lh):
    before = _rates(fortran, lh)
    species = {"H"}
    _set_switches(fortran, bulk=True, species="H")
    after = _rates(fortran, lh)
    for reaction, old, new in zip(lh, before, after, strict=True):
        if _is_bulk_reaction_of(reaction, species):
            assert new > old  # hopping at 10 K is far slower than a vibration
        else:
            assert new == old


def test_barrierless_rate_does_not_depend_on_temperature(fortran, lh):
    _set_switches(fortran, bulk=True, species="H")
    net, rate = fortran.network, fortran.surfacereactions.diffusionreactionrate
    barrierless = [
        r["index"] for r in lh if _is_bulk_reaction_of(r, {"H"}) and net.gama[r["index"] - 1] == 0.0
    ]
    assert barrierless
    for j in barrierless:
        assert rate(j, 10.0) == rate(j, 30.0)


def test_barrier_gives_boltzmann_factor_without_tunnelling(fortran, lh):
    _set_switches(fortran, bulk=True, species="H", tunnelling=False)
    net, rate = fortran.network, fortran.surfacereactions.diffusionreactionrate
    with_barrier = [
        r["index"] for r in lh if _is_bulk_reaction_of(r, {"H"}) and net.gama[r["index"] - 1] > 0.0
    ]
    assert with_barrier
    for j in with_barrier:
        barrier = net.gama[j - 1]
        ratio = rate(j, 20.0) / rate(j, 40.0)
        assert ratio == pytest.approx(np.exp(-barrier / 20.0 + barrier / 40.0), rel=1e-10)


def test_tunnelling_switch(fortran, lh):
    """reacProb is the exponent: Ea/T without tunnelling, never larger with it."""
    net, surf = fortran.network, fortran.surfacereactions
    changed = 0
    for reaction in lh:
        j, (i1, i2) = reaction["index"], reaction["ice"]
        barrier = net.gama[j - 1]
        _set_switches(fortran, bulk=False, species="", tunnelling=False)
        thermal = surf.reacprob(j, i1, i2, TEMPERATURE)
        assert thermal == pytest.approx(barrier / TEMPERATURE, rel=1e-12, abs=0.0)
        _set_switches(fortran, bulk=False, species="", tunnelling=True)
        default = surf.reacprob(j, i1, i2, TEMPERATURE)
        assert default <= thermal
        changed += default < thermal
    assert changed > 0, "tunnelling should lower the exponent of at least one reaction at 10 K"
    assert fortran.defaultparameters.reactionbarriertunneling
