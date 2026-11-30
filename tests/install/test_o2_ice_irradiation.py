"""Integration test of the laboratory-irradiation features on an O2 ice.

Builds UCLCHEM with the ``o2_ice_irradiation`` network, runs the slab of
``examples/o2_ice_irradiation`` in a fresh interpreter and checks:

- conservation of oxygen;
- the ozone and atomic oxygen abundances against the MONACO model of Shingledecker et al.
  (2019, ApJ 876, 140), with and without non-diffusive bulk reactions;
- the ion flux (``ionFlux``): no chemistry without it, and yields that scale with it;
- desorption of excited surface species (``excitedDesorptionProbability``).

Like ``test_network_cloud_model_runs`` this recompiles the package. The default network is
rebuilt afterwards, so the test leaves the installation as it found it.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from uclchem.makerates.makerates import run_makerates

ROOT = Path(__file__).parent.parent.parent
NETWORK = ROOT / "examples" / "o2_ice_irradiation" / "network" / "user_settings.yaml"
DEFAULT_NETWORK = ROOT / "Makerates" / "user_settings.yaml"
EXAMPLE = ROOT / "examples" / "o2_ice_irradiation"

pytestmark = pytest.mark.timeout(1800)

DRIVER = """
import json, sys
sys.path.insert(0, {example!r})
import run_o2_ice as lab

def summary(table):
    atoms = lab.oxygen_atoms(table)
    gas = sum(n * table[s].to_numpy() for s, n in lab.OXYGEN_ATOMS.items())
    return {{
        "fluence": table["fluence_cm2"].tolist(),
        "o3_over_o2": (table["@O3"] / table["@O2"]).tolist(),
        "o_over_o2": (table["@O"] / table["@O2"]).tolist(),
        "atoms_final_over_initial": float(atoms[-1] / atoms[0]),
        "gas_atoms_over_initial": float(gas[-1] / atoms[0]),
    }}

if __name__ == "__main__":
    results = {{
        "nondiffusive": summary(lab.irradiate(True)),
        "diffusive": summary(lab.irradiate(False)),
        "no_beam": summary(lab.irradiate(True, flux=0.0)),
        "early": summary(lab.irradiate(True, fluence=2.0e13)),
        "early_ten_times_flux": summary(lab.irradiate(True, flux=10 * lab.FLUX, fluence=2.0e14)),
        "desorb_p0": summary(lab.irradiate(True, desorb=True, excited_desorption_probability=0.0)),
        "desorb_p1": summary(lab.irradiate(True, desorb=True, excited_desorption_probability=1.0)),
        "desorb_p1_master_off": summary(lab.irradiate(True, desorb=False, excited_desorption_probability=1.0)),
    }}
    with open({output!r}, "w") as f:
        json.dump(results, f)
"""


def _install() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "pip", "install", "."],
        text=True,
        capture_output=True,
        cwd=str(ROOT),
        timeout=600,
        check=False,
    )
    assert result.returncode == 0, f"pip install failed:\n{result.stdout}\n{result.stderr}"


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    """Build the O2 network, run every case in a fresh interpreter, restore the default build."""
    output = tmp_path_factory.mktemp("o2_ice") / "results.json"
    try:
        run_makerates(str(NETWORK), write_files=True)
        _install()
        run = subprocess.run(
            [sys.executable, "-c", DRIVER.format(example=str(EXAMPLE), output=str(output))],
            text=True,
            capture_output=True,
            timeout=1200,
            check=False,
        )
        assert run.returncode == 0, f"O2 ice runs failed:\n{run.stdout}\n{run.stderr}"
    finally:
        run_makerates(str(DEFAULT_NETWORK), write_files=True)
        _install()
    return json.loads(output.read_text())


@pytest.fixture(scope="module")
def monaco():
    return np.genfromtxt(EXAMPLE / "monaco_reference.csv", delimiter=",", names=True)


def _at(case: dict, key: str, fluence: float) -> float:
    return float(np.exp(np.interp(np.log(fluence), np.log(case["fluence"][1:]), np.log(case[key][1:]))))


def _reference(monaco, column: str, fluence: float) -> float:
    return float(np.exp(np.interp(np.log(fluence), np.log(monaco["fluence_cm2"]), np.log(monaco[column]))))


@pytest.mark.parametrize(
    "case", ["nondiffusive", "diffusive", "no_beam", "early", "desorb_p0", "desorb_p1"]
)
def test_oxygen_is_conserved(results, case):
    assert results[case]["atoms_final_over_initial"] == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("fluence", [1.3e12, 1.3e13, 1.0e15, 1.0e16])
def test_ozone_with_non_diffusive_bulk_matches_monaco(results, monaco, fluence):
    ours = _at(results["nondiffusive"], "o3_over_o2", fluence)
    theirs = _reference(monaco, "nondiffusive_O3_over_O2", fluence)
    assert ours == pytest.approx(theirs, rel=0.06)


def test_atomic_oxygen_with_non_diffusive_bulk(results, monaco):
    """O is lower than in MONACO by sqrt(2.14), the ratio of the vibrational frequencies."""
    ours = _at(results["nondiffusive"], "o_over_o2", 1.0e15)
    theirs = _reference(monaco, "nondiffusive_O_over_O2", 1.0e15)
    assert ours / theirs == pytest.approx(1.0 / np.sqrt(2.14), rel=0.03)


@pytest.mark.parametrize("fluence", [1.3e12, 1.3e13])
def test_thermal_hopping_matches_monaco_at_low_fluence(results, monaco, fluence):
    for key, column in (("o3_over_o2", "diffusive_O3_over_O2"), ("o_over_o2", "diffusive_O_over_O2")):
        assert _at(results["diffusive"], key, fluence) == pytest.approx(
            _reference(monaco, column, fluence), rel=0.10
        )


def test_non_diffusive_reactions_keep_atomic_oxygen_low(results):
    """The physical point of the 2019 paper: without them O cannot recombine at 5 K."""
    assert results["nondiffusive"]["o_over_o2"][-1] < 1e-6
    assert results["diffusive"]["o_over_o2"][-1] > 0.5
    assert results["nondiffusive"]["o3_over_o2"][-1] > results["diffusive"]["o3_over_o2"][-1] * 0.8


def test_nothing_happens_without_the_beam(results):
    """Without ions there is no source of O or O3.

    Not exactly zero: species are held at a floor abundance of 1e-30, and floor-level excited
    species reacting at vibrational frequencies make ~1e-11 of O3 over the run.
    """
    assert results["no_beam"]["o3_over_o2"][-1] < 1e-9
    assert results["no_beam"]["o_over_o2"][-1] < 1e-9
    assert results["nondiffusive"]["o3_over_o2"][-1] > 1e-3


def test_early_ozone_depends_on_fluence_not_on_flux(results):
    """In the linear regime the same fluence gives the same O3, whatever the flux.

    The two runs do not share output times, so they are compared at one fluence by
    interpolation; a tenfold error in the flux would show as a factor of ten.
    """
    fluence = 5.0e12
    for case in ("early", "early_ten_times_flux"):
        assert results[case]["fluence"][1] < fluence < results[case]["fluence"][-1]
    assert _at(results["early_ten_times_flux"], "o3_over_o2", fluence) == pytest.approx(
        _at(results["early"], "o3_over_o2", fluence), rel=0.05
    )


def test_excited_surface_species_desorb_only_when_asked(results):
    assert results["desorb_p0"]["gas_atoms_over_initial"] < 1e-12
    assert results["desorb_p1_master_off"]["gas_atoms_over_initial"] < 1e-12
    # two surface layers of 8700: a few times 1e-3 of the ice is sputtered by 2.5e16 H+ cm-2
    assert 1e-3 < results["desorb_p1"]["gas_atoms_over_initial"] < 2e-2
