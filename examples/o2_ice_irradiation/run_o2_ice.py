"""Proton irradiation of a pure O2 ice: a laboratory experiment simulated with UCLCHEM.

Set-up of Fig. 1 of Shingledecker, Vasyunin, Herbst & Caselli (2019, ApJ 876, 140):
100 keV H+ on a 1 micron O2 ice at 5 K (experiment of Baragiola et al. 1999).

UCLCHEM must be built with the network in the ``network`` directory next to this file
(see README.md in this directory).

The slab is set up with ``uclchem.experiment``; see that module for how a slab of ice is
represented with the cloud model.

Usage:
    python run_o2_ice.py [output directory]

writes o2_ice_nondiffusive.csv and o2_ice_diffusive.csv (bulk radicals reacting without
diffusion, and by thermal hopping only).
"""

import sys
from pathlib import Path

import numpy as np

import uclchem
from uclchem import experiment

# --- experiment ----------------------------------------------------------------------------
THICKNESS = 1.0e-4  # cm
ICE_DENSITY = 5.7e22  # molecules cm-3
SITE_DENSITY = 6.55e14  # cm-2, used to count the monolayers of the slab
FLUX = 1.0e11  # H+ cm-2 s-1
FLUENCE = 2.5e16  # H+ cm-2 at the end of the run
TEMPERATURE = 5.0  # K

OXYGEN_ATOMS = {"O": 1, "O2": 2, "O3": 3}
OUTPUT_SPECIES = ["O", "O2", "O3"] + [p + s + x for p in "#@" for s in OXYGEN_ATOMS for x in ("", "*")]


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
    start = experiment.ice_slab({"O2": 1.0}, THICKNESS, ICE_DENSITY, site_density=SITE_DENSITY)
    end = {"fluence": fluence} if flux > 0 else {"duration": FLUENCE / FLUX}
    params = experiment.irradiation_parameters(
        TEMPERATURE,
        ion_flux=flux,
        **end,
        desorb=desorb,
        nondiffusivebulk=non_diffusive,
        nondiffusivespecies="O",
        reactionbarriertunneling=barrier_tunnelling,
        exciteddesorptionprobability=excited_desorption_probability,
    )
    model = uclchem.model.Cloud(param_dict=params, starting_chemistry=start)
    model.check_error()
    physics, chemistry = model.get_dataframes(joined=False)
    table = chemistry[[c for c in OUTPUT_SPECIES + ["BULK", "SURFACE"] if c in chemistry.columns]].copy()
    table.insert(0, "time_s", physics["Time"].to_numpy() * experiment.seconds_per_year())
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
    layers = experiment.monolayers(THICKNESS, ICE_DENSITY, SITE_DENSITY)
    print(f"{layers:.0f} monolayers; abundance of one monolayer {experiment.abundance_per_monolayer():.3e}")
    for label, non_diffusive in (("nondiffusive", True), ("diffusive", False)):
        table = irradiate(non_diffusive)
        table.to_csv(outdir / f"o2_ice_{label}.csv", index=False)
        last = table.iloc[-1]
        print(
            f"{label:13s} bulk O3/O2 = {last['@O3'] / last['@O2']:.3e}, "
            f"bulk O/O2 = {last['@O'] / last['@O2']:.3e} at {last['fluence_cm2']:.2e} H+ cm-2"
        )
