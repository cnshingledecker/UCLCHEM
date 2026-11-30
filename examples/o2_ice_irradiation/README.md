# Proton irradiation of an O2 ice

A laboratory experiment simulated with UCLCHEM: 100 keV protons on a pure O2 ice at 5 K
(Baragiola et al. 1999), as modelled with the MONACO code in Fig. 1 of Shingledecker,
Vasyunin, Herbst & Caselli (2019, ApJ 876, 140). It exercises

- radiolysis by an ion beam (`CRS` reactions with the `ionFlux` parameter),
- explicit reactions of excited (suprathermal) species (`auto_excited_reactions: False`),
- non-diffusive bulk reactions of radicals (`nonDiffusiveBulk`, `nonDiffusiveSpecies`),
- optionally, desorption of excited surface species (`excitedDesorptionProbability`).

## Running it

The network is in `network/`. UCLCHEM compiles its network
in, so build it first; this replaces the default network until that is rebuilt.

    python -c "from uclchem.makerates.makerates import run_makerates; run_makerates('examples/o2_ice_irradiation/network/user_settings.yaml', write_files=True)"
    pip install .
    python examples/o2_ice_irradiation/run_o2_ice.py

To go back to the default network, run Makerates on `Makerates/user_settings.yaml` and
`pip install .` again.

## What to expect

With non-diffusive bulk reactions of atomic O, ozone reaches a steady state of
O3/O2 = 1.5e-2 in the bulk by a fluence of about 1e14 H+ cm-2 and atomic O stays near
2e-8 of O2. With thermal hopping only, O atoms cannot recombine at 5 K and accumulate to
more than the O2 abundance, and O3 levels off lower. The experiment is matched only by the
first.

`monaco_reference.csv` holds the bulk O3/O2 and O/O2 ratios of the two MONACO models. UCLCHEM
agrees with them as follows (UCLCHEM / MONACO):

| Case | O3/O2, fluence < 1e13 | O3/O2, steady state | O/O2, steady state |
|---|---|---|---|
| non-diffusive | 1.00-1.01 | 1.04 | 0.69 |
| thermal hopping | 1.01-1.08 | 1.39 | 1.95 |

The O/O2 ratio of 0.69 follows from the vibrational frequencies: UCLCHEM's are 2.14 times
those of that MONACO model (surface site density 1.5e15 against 6.55e14 cm-2, and the factor
2 of Hasegawa et al. 1992 under the square root), so O + O is 2.14 times faster and the
steady-state O abundance is lower by sqrt(2.14). The differences in the thermal-hopping case
at high fluence have not been traced; a likely contribution is that Makerates normalises the
branching ratios of O* + O to 1, while the MONACO coefficients sum to 2.5.

## How the slab is set up

See the docstring of `run_o2_ice.py`. The network, with its sources, is documented in the
header of `network/grain_reactions.csv`.

`tests/install/test_o2_ice_irradiation.py` builds the network, runs this example and checks
the numbers above, conservation of oxygen, the dependence on the ion flux and the
desorption of excited surface species.

## Not for interstellar runs as it stands

In a cloud model with this network, oxygen is not conserved: it grows by about 1% in
1e4 yr. UCLCHEM holds every species at a floor abundance of 1e-30 when it evaluates the
ODEs, and excited species relax at their vibrational frequency (~1e12 s-1), so each
excited species is a source of ~1e-18 s-1 of its ground state. In the slab runs here the
radiolysis source is many orders of magnitude larger and the effect is invisible
(conservation to 1e-6), but over astrophysical times it is not. Replacing the floor by zero
for these species removes the source but makes the solver fail to converge. A robust cure is
probably to treat excited species in steady state instead of integrating them.
