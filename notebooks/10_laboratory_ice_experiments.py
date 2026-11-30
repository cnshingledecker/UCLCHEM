# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.18.1
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Simulating Laboratory Ice Experiments
#
# UCLCHEM follows a parcel of interstellar gas with dust grains, but the same solid-state
# chemistry can be run for a slab of ice in a vacuum chamber. This notebook shows how to set
# up such a slab with `uclchem.experiment`, and describes the parameters that control ion
# irradiation and the reactions of radicals and excited species in the ice.
#
# A complete, validated case (proton irradiation of O$_2$ ice, compared with a published
# model) is in `examples/o2_ice_irradiation`.

# %%
import numpy as np

import uclchem
from uclchem import experiment

# %% [markdown]
# ## A slab of ice
#
# The model has no notion of a slab: abundances are per hydrogen nucleus, and the amount of
# ice is counted in monolayers on a grain,
#
# $$N_{\rm layers} = X_{\rm ice}\,\frac{n_{\rm H}/n_{\rm dust}}{N_{\rm sites}} .$$
#
# `experiment.ice_slab` chooses the ice abundance so that this number is the number of
# monolayers of the slab, `thickness * ice_density / site_density`, and puts the top layers
# in the surface phase (`#`) and the rest in the bulk (`@`). Ice abundances divided by their
# total are then fractions of the ice, and the gas density, which is arbitrary, does not
# enter the ice chemistry.

# %%
thickness = 1.0e-5  # cm (0.1 micron)
ice_density = 3.0e22  # molecules cm-3
composition = {"H2O": 10, "CO": 1}

start = experiment.ice_slab(composition, thickness, ice_density)

names = uclchem.utils.get_species()
layers = experiment.monolayers(thickness, ice_density)
one_layer = experiment.abundance_per_monolayer()
print(f"{layers:.0f} monolayers; one monolayer is an abundance of {one_layer:.3e}")
for species in ("#H2O", "#CO", "@H2O", "@CO"):
    print(f"{species:5s} {start[names.index(species)] / one_layer:8.2f} monolayers")

# %% [markdown]
# The surface is two monolayers thick by default (`surface_layers`). In a cloud model that
# thickness is maintained as material accretes; in a slab nothing accretes, so the surface
# keeps the size it is given here. The site density used to count the layers can be set with
# `site_density`.
#
# ## Running the slab
#
# `experiment.irradiation_parameters` returns a parameter dictionary for the `Cloud` model
# with everything that belongs to the interstellar medium switched off: no freeze-out, no
# cosmic rays, no radiation field and no desorption. It takes the temperature and either a
# duration in seconds or, with an ion beam, a fluence. Any model parameter can be passed as
# a keyword and overrides these defaults.

# %%
params = experiment.irradiation_parameters(10.0, duration=3600.0)
params

# %%
model = uclchem.model.Cloud(param_dict=params, starting_chemistry=start)
model.check_error()
physics, chemistry = model.get_dataframes(joined=False)

seconds = physics["Time"] * experiment.seconds_per_year()
print(f"{len(seconds)} outputs up to {seconds.iloc[-1]:.0f} s at {physics['dustTemp'].iloc[-1]:.0f} K")
change = np.abs(chemistry[["#H2O", "@H2O", "#CO", "@CO"]].iloc[-1] / chemistry[["#H2O", "@H2O", "#CO", "@CO"]].iloc[0] - 1)
print(f"largest relative change of the ice: {change.max():.1e}")

# %% [markdown]
# An ice left alone at 10 K does nothing, as it should. Note that the model writes its
# output on a fixed grid of times and stops at the last grid point not after the requested
# end, so the last output can be somewhat earlier than asked for.
#
# ## Ion irradiation
#
# Radiolysis is described by `CRS` reactions in the grain network. Their three coefficients
# are a branching fraction, the radiochemical yield $G$ (per 100 eV) and the electronic
# stopping cross-section $S_e$ (eV cm$^2$) of the projectile in that ice; the rate is
#
# $$k = f_{\rm br}\,\frac{G}{100}\,S_e\,\phi .$$
#
# In a cloud model $\phi$ is the cosmic-ray flux. For an experiment, set the parameter
# `ionFlux` to the flux of the beam in cm$^{-2}$ s$^{-1}$:
#
# ```python
# start = experiment.ice_slab({"O2": 1.0}, 1e-4, 5.7e22, site_density=6.55e14)
# params = experiment.irradiation_parameters(
#     5.0, ion_flux=1e11, fluence=2.5e16,
#     nondiffusivebulk=True, nondiffusivespecies="O",
# )
# model = uclchem.model.Cloud(param_dict=params, starting_chemistry=start)
# ```
#
# The default network has no `CRS` reactions, so this needs a network that does; the one in
# `examples/o2_ice_irradiation/network` is built for exactly this run. Radiolysis products
# can be excited (suprathermal) species, written with a trailing `*`. Makerates adds their
# relaxation to the ground state, and either generates their reactions from those of the
# ground state or, with `auto_excited_reactions: False` in the Makerates settings, takes
# them as written in the reaction file.
#
# ## Parameters for ice experiments
#
# | Parameter | Default | Meaning |
# |---|---|---|
# | `ionFlux` | -1 | Flux of energetic ions (cm$^{-2}$ s$^{-1}$) for the `CRS` reactions. Negative: use the cosmic-ray flux set by `zeta`. |
# | `nonDiffusiveBulk` | False | Bulk reactions of the species in `nonDiffusiveSpecies` proceed without diffusion (Shingledecker et al. 2019). |
# | `nonDiffusiveSpecies` | "" | Comma separated species names without phase prefix, e.g. `"O,OH"`. |
# | `reactionBarrierTunneling` | True | Let grain reactions tunnel through their activation barrier; if False only thermal activation is used. |
# | `excitedDesorptionProbability` | 0 | Probability that an excited surface species that is quenched leaves the grain instead of relaxing on it. Needs `desorb=True`. |
#
# **Non-diffusive reactions.** At laboratory and dense-cloud temperatures radicals cannot
# hop through the bulk of an ice, yet experiments show that they react. With
# `nonDiffusiveBulk`, a bulk reaction of a listed species has the rate
#
# $$k = \alpha\,\kappa\,(\nu_1 + \nu_2)\,\frac{n_{\rm H}/n_{\rm dust}}{N_{\rm sites}},$$
#
# where $\nu$ are the vibrational frequencies of the reactants and $\kappa$ the probability
# of crossing the activation barrier: the hopping rates of the usual expression are
# replaced by the vibrational frequencies and nothing competes with reaction. Reactions of
# excited species always have this form, on the surface and in the bulk.
#
# **Temperature.** A model can be run below 10 K: the temperature given is kept unless
# heating and cooling are switched on.
#
# **A limitation.** Networks with excited species should not yet be used for interstellar
# runs. The abundance floor used when the equations are evaluated, combined with the very
# fast relaxation of excited species, acts as a small source of their ground states that
# adds up over astrophysical times (about 1% of the oxygen in $10^4$ yr for the O$_2$
# network). In an experiment the radiolysis itself is many orders of magnitude faster and
# the effect is not visible.
