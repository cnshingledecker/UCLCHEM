"""Makerates handling of excited species, radiolysis and identical products.

A small oxygen ice network is built on top of the ``small_chemistry`` test network:
ground-state and excited O, O2 and O3, radiolysis (CRS) of O2, and two-body reactions
written explicitly, including ones with excited reactants or products and with two
identical products.
"""

import shutil
from pathlib import Path

import pytest

from uclchem.makerates.makerates import run_makerates

SMALL = Path(__file__).parent.parent / "install" / "networks" / "small_chemistry"
UMIST = Path(__file__).parent.parent.parent / "Makerates" / "data" / "databases" / "umist22.csv"

EXTRA_SPECIES = """O3,48,0,0,0,0,0
#O3,48,1833,0,0,0,0
#O*,16,1660,0,0,0,0
#O2*,32,930,0,0,0,0
#O3*,48,1833,0,0,0,0
"""

EXTRA_REACTIONS = """#O,#O,LH,#O2,,,,1.0,0,0,,,,
#O,#O3,LH,#O2,#O2,,,1.0,0,2400,,,,
#O,#O2,LH,#O3*,,,,1.0,0,190,,,,
#O*,#O2,LH,#O3*,,,,0.5,0,0,,,,
#O*,#O2,LH,#O,#O2,,,0.5,0,0,,,,
#O2*,#O2,LH,#O2,#O2,,,1.0,0,0,,,,
#O2,CRS,,#O*,#O*,,,1.0,6.81,4.6E-14,,,,
#O2,CRS,,#O,#O,,,0.5,5.81,4.6E-14,,,,
"""


def _build(tmp_path: Path, auto_excited_reactions: bool):
    shutil.copy(SMALL / "species.csv", tmp_path / "species.csv")
    shutil.copy(SMALL / "grain_reactions.csv", tmp_path / "grain_reactions.csv")
    with (tmp_path / "species.csv").open("a") as f:
        f.write(EXTRA_SPECIES)
    with (tmp_path / "grain_reactions.csv").open("a") as f:
        f.write(EXTRA_REACTIONS)
    (tmp_path / "user_settings.yaml").write_text(
        "species_file: species.csv\n"
        f"database_reaction_file: {UMIST}\n"
        "database_reaction_type: UMIST\n"
        "custom_reaction_file: grain_reactions.csv\n"
        "custom_reaction_type: UCL\n"
        "add_crp_photo_to_grain: False\n"
        f"auto_excited_reactions: {auto_excited_reactions}\n"
    )
    return run_makerates(str(tmp_path / "user_settings.yaml"), write_files=False)


def _of_type(network, reaction_type: str) -> list:
    return [r for r in network.get_reaction_list() if r.get_reaction_type() == reaction_type]


def _species_of(reaction) -> list[str]:
    return [x for x in [*reaction.get_reactants(), *reaction.get_products()] if x != "NAN"]


@pytest.fixture(scope="module")
def explicit(tmp_path_factory):
    return _build(tmp_path_factory.mktemp("explicit"), auto_excited_reactions=False)


@pytest.fixture(scope="module")
def automatic(tmp_path_factory):
    return _build(tmp_path_factory.mktemp("automatic"), auto_excited_reactions=True)


def test_automatic_generation_is_the_default_behaviour(automatic):
    assert len(_of_type(automatic, "EXSOLID")) > 0


def test_explicit_mode_generates_no_exsolid(explicit):
    assert _of_type(explicit, "EXSOLID") == []


def test_explicit_mode_still_relaxes_every_excited_species(explicit):
    relaxing = {r.get_reactants()[0] for r in _of_type(explicit, "EXRELAX")}
    assert relaxing == {"#O*", "#O2*", "#O3*", "@O*", "@O2*", "@O3*"}


@pytest.mark.parametrize("network_name", ["explicit", "automatic"])
def test_surface_excited_species_can_desorb(network_name, request):
    """EXDES: one reaction per surface excited species, to the ground-state gas species."""
    network = request.getfixturevalue(network_name)
    exdes = {
        (r.get_reactants()[0], tuple(p for p in r.get_products() if p != "NAN"))
        for r in _of_type(network, "EXDES")
    }
    assert exdes == {("#O*", ("O",)), ("#O2*", ("O2",)), ("#O3*", ("O3",))}


@pytest.mark.parametrize("network_name", ["explicit", "automatic"])
def test_every_product_of_an_ice_reaction_is_a_species(network_name, request):
    """A product missing from the species list is silently dropped from the ODEs.

    Excited surface species used to desorb to non-existent gas-phase excited species
    (#O* -> O*), which removed their atoms from the model.
    """
    network = request.getfixturevalue(network_name)
    names = {s.get_name() for s in network.get_species_list()}
    for reaction in network.get_reaction_list():
        if reaction.get_reactants()[0][0] not in "#@":
            continue  # gas-phase reactions may list PHOTON; electrons freeze out to nothing
        missing = [p for p in reaction.get_products() if p != "NAN" and p not in names]
        assert not missing, f"{reaction} has products that are not species: {missing}"


@pytest.mark.parametrize("reaction_type", ["THERM", "DESCR", "DEUVCR", "DESOH2"])
def test_excited_surface_species_desorb_in_the_ground_state(explicit, reaction_type):
    products = {
        r.get_reactants()[0]: r.get_products()[0]
        for r in _of_type(explicit, reaction_type)
        if "*" in r.get_reactants()[0]
    }
    assert products["#O*"] == "O"
    assert products["#O2*"] == "O2"
    assert products["#O3*"] == "O3"


def test_explicit_excited_reactions_are_kept_on_surface_and_in_bulk(explicit):
    lh = {(tuple(r.get_reactants()[:2]), tuple(p for p in r.get_products() if p != "NAN")) for r in _of_type(explicit, "LH")}
    for prefix in "#@":
        o_star, o, o2, o3_star = (prefix + name for name in ("O*", "O", "O2", "O3*"))
        assert ((o_star, o2), (o3_star,)) in lh
        assert ((o_star, o2), (o, o2)) in lh
        assert ((o, o2), (o3_star,)) in lh


def test_radiolysis_is_copied_to_the_bulk(explicit):
    crs = _of_type(explicit, "CRS")
    surface = [r for r in crs if r.get_reactants()[0] == "#O2"]
    bulk = [r for r in crs if r.get_reactants()[0] == "@O2"]
    assert len(surface) == 2
    assert len(bulk) == 2
    for s in surface:
        twin = [b for b in bulk if [p.replace("@", "#") for p in b.get_products()] == s.get_products()]
        assert len(twin) == 1
        assert (twin[0].get_alpha(), twin[0].get_beta(), twin[0].get_gamma()) == (
            s.get_alpha(),
            s.get_beta(),
            s.get_gamma(),
        )


def test_no_chemical_desorption_of_or_to_excited_species(explicit):
    lhdes = _of_type(explicit, "LHDES")
    assert lhdes, "ground-state reactions should still have a desorption branch"
    for reaction in lhdes:
        assert not any("*" in name for name in _species_of(reaction))
    names = {s.get_name() for s in explicit.get_species_list()}
    assert not any(name.endswith("*") and name[0] not in "#@" for name in names)


def test_identical_products_give_one_desorption_branch(explicit):
    """#O + #O3 -> #O2 + #O2 has one LHDES variant, carrying the whole branching ratio."""
    variants = [
        r
        for r in _of_type(explicit, "LHDES")
        if sorted(r.get_reactants()[:2]) == ["#O", "#O3"]
    ]
    assert len(variants) == 1
    assert sorted(p for p in variants[0].get_products() if p != "NAN") == ["#O2", "O2"]
    assert variants[0].get_alpha() == pytest.approx(1.0)
