"""Proton irradiation of a pure O2 ice: a laboratory experiment simulated with UCLCHEM.

Set-up of Fig. 1 of Shingledecker, Vasyunin, Herbst & Caselli (2019, ApJ 876, 140):
100 keV H+ on a 1 micron O2 ice at 5 K (experiment of Baragiola et al. 1999).

UCLCHEM must be built with the network in the ``network`` directory next to this file
(see README.md in this directory).

A slab of ice is represented with the ordinary cloud model:
  - no freeze-out, no cosmic rays, no UV, so the gas is inert;
  - the ice abundance is chosen so that
        (ice abundance) x (gas-to-dust number ratio) / (sites per grain)
    equals the number of monolayers in the slab; ice abundances divided by their total are
    then fractions of the ice, and nothing depends on the (arbitrary) gas density;
  - the ion beam enters through ``ionflux``; the electronic stopping cross-section is the
    third coefficient of the CRS reactions in the network.

Usage:
    python run_o2_ice.py [output directory]

writes o2_ice_nondiffusive.csv and o2_ice_diffusive.csv (bulk radicals reacting without
diffusion, and by thermal hopping only).
"""

import sys
from pathlib import Path

import numpy as np

import uclchem
from uclchem.model import get_species_names

# --- experiment ----------------------------------------------------------------------------
THICKNESS = 1.0e-4  # cm
ICE_DENSITY = 5.7e22  # molecules cm-3
SITE_DENSITY = 6.55e14  # cm-2, used to count the monolayers of the slab
FLUX = 1.0e11  # H+ cm-2 s-1
FLUENCE = 2.5e16  # H+ cm-2 at the end of the run
TEMPERATURE = 5.0  # K

# --- UCLCHEM grain constants (surfacereactions.f90) ----------------------------------------
AMU = 1.66053892e-24
GRAIN_RADIUS, GRAIN_DENSITY, GAS_DUST_MASS_RATIO = 1.0e-5, 3.0, 100.0
SURFACE_SITE_DENSITY = 1.5e15
NUM_MONOLAYERS_IS_SURFACE = 2.0
GAS_DUST_DENSITY_RATIO = 4.0 * np.pi * GRAIN_RADIUS**3 * GRAIN_DENSITY * GAS_DUST_MASS_RATIO / (3.0 * AMU)
NUM_SITES_PER_GRAIN = GRAIN_RADIUS**2 * SURFACE_SITE_DENSITY * 4.0 * np.pi

N_LAYERS = THICKNESS * ICE_DENSITY / SITE_DENSITY
ABUNDANCE_PER_LAYER = NUM_SITES_PER_GRAIN / GAS_DUST_DENSITY_RATIO
SECONDS_PER_YEAR = 3.15576e7

OXYGEN_ATOMS = {"O": 1, "O2": 2, "O3": 3}
OUTPUT_SPECIES = ["O", "O2", "O3"] + [p + s + x for p in "#@" for s in OXYGEN_ATOMS for x in ("", "*")]


def pure_o2_slab() -> np.ndarray:
    """Starting abundances: two surface layers and the rest of the slab as bulk O2."""
    names = list(get_species_names())
    start = np.zeros(len(names))
    start[names.index("H2")] = 0.5  # inert carrier: abundances are per H nucleus
    start[names.index("#O2")] = NUM_MONOLAYERS_IS_SURFACE * ABUNDANCE_PER_LAYER
    start[names.index("@O2")] = (N_LAYERS - NUM_MONOLAYERS_IS_SURFACE) * ABUNDANCE_PER_LAYER
    start[names.index("SURFACE")] = start[names.index("#O2")]
    start[names.index("BULK")] = start[names.index("@O2")]
    return start


def irradiate(
    non_diffusive: bool,
    *,
    flux: float = FLUX,
    fluence: float = FLUENCE,
    desorb: bool = False,
    excited_desorption_probability: float = 0.0,
    barrier_tunnelling: bool = False,
):
    """Irradiate the slab and return a table of abundances against time and fluence.

    The run lasts until ``fluence`` is reached; with ``flux = 0`` it lasts as long as the
    default experiment, so that an unirradiated slab can be followed.
    """
    duration = fluence / flux if flux > 0 else FLUENCE / FLUX
    params = {
        "initialTemp": TEMPERATURE,
        "initialDens": 1.0e4,
        "finalTime": duration / SECONDS_PER_YEAR,
        "freefall": False,
        "freezeFactor": 0.0,
        "zeta": 0.0,
        "radfield": 0.0,
        "baseAv": 100.0,
        "desorb": desorb,
        "thermdesorb": False,
        "ionflux": flux,
        "nondiffusivebulk": non_diffusive,
        "nondiffusivespecies": "O",
        "reactionbarriertunneling": barrier_tunnelling,
        "exciteddesorptionprobability": excited_desorption_probability,
    }
    model = uclchem.model.Cloud(param_dict=params, starting_chemistry=pure_o2_slab())
    model.check_error()
    physics, chemistry = model.get_dataframes(joined=False)
    table = chemistry[[c for c in OUTPUT_SPECIES + ["BULK", "SURFACE"] if c in chemistry.columns]].copy()
    table.insert(0, "time_s", physics["Time"].to_numpy() * SECONDS_PER_YEAR)
    table.insert(1, "fluence_cm2", table["time_s"] * flux)
    return table


def oxygen_atoms(table) -> np.ndarray:
    """Total number of O atoms per H nucleus in gas and ice, for conservation checks."""
    total = np.zeros(len(table))
    for column in table.columns:
        base = column.lstrip("#@").rstrip("*")
        if base in OXYGEN_ATOMS:
            total += OXYGEN_ATOMS[base] * table[column].to_numpy()
    return total


if __name__ == "__main__":
    outdir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
    outdir.mkdir(parents=True, exist_ok=True)
    print(f"{N_LAYERS:.0f} monolayers; abundance of one monolayer {ABUNDANCE_PER_LAYER:.3e}")
    for label, non_diffusive in (("nondiffusive", True), ("diffusive", False)):
        table = irradiate(non_diffusive)
        table.to_csv(outdir / f"o2_ice_{label}.csv", index=False)
        last = table.iloc[-1]
        print(
            f"{label:13s} bulk O3/O2 = {last['@O3'] / last['@O2']:.3e}, "
            f"bulk O/O2 = {last['@O'] / last['@O2']:.3e} at {last['fluence_cm2']:.2e} H+ cm-2"
        )
