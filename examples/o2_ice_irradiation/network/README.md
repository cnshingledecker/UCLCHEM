# O2 ice irradiation network

Oxygen-only ice chemistry (O, O2, O3 and their excited states) on top of the
`small_chemistry` test network, for simulating the proton irradiation of an O2 ice
(Shingledecker et al. 2019, ApJ 876, 140). It is the only network in the repository with working radiolysis
(`CRS`) reactions and excited species, and it lists the reactions of excited species
explicitly (`auto_excited_reactions: False`).

The reactions, G-values and the stopping cross-section are those of the MONACO model of
that paper; see the header of `grain_reactions.csv`. Binding energies: O 1660 K, O2 930 K,
O3 1833 K, used for the surface, bulk and excited species alike.

Used by the example in the parent directory and by `tests/install/test_o2_ice_irradiation.py`.
It is kept out of `tests/install/networks` because the generic cloud-model test there runs
an interstellar model, for which this network is not suited (see the parent README).
