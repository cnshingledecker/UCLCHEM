"""Helpers for simulating laboratory ice experiments with the cloud model.

UCLCHEM follows abundances per hydrogen nucleus in a gas with grains. A slab of ice in a
vacuum chamber can still be modelled with :class:`uclchem.model.Cloud`:

- freeze-out, cosmic rays and the interstellar radiation field are switched off, so the gas
  does nothing;
- the ice abundance is chosen so that the number of monolayers UCLCHEM derives from it,
  ``abundance * GAS_DUST_DENSITY_RATIO / NUM_SITES_PER_GRAIN``, is the number of monolayers
  in the slab. Ice abundances divided by their total are then fractions of the ice, and the
  (arbitrary) gas density does not enter the ice chemistry;
- an ion beam is given by ``ionFlux``; the electronic stopping cross-section is the third
  coefficient of the ``CRS`` reactions of the network.

Example
-------
>>> from uclchem import experiment
>>> start = experiment.ice_slab({"O2": 1.0}, thickness=1e-4, ice_density=5.7e22)  # doctest: +SKIP
>>> params = experiment.irradiation_parameters(5.0, ion_flux=1e11, fluence=2.5e16)  # doctest: +SKIP
>>> model = uclchem.model.Cloud(param_dict=params, starting_chemistry=start)  # doctest: +SKIP

See ``examples/o2_ice_irradiation`` for a complete case.
"""

from collections.abc import Mapping
from typing import Any

import numpy as np
import uclchemwrap

from uclchem.utils import get_species

_INERT_CARRIER = "H2"  # abundances are per H nucleus, so the gas has to hold the hydrogen


def seconds_per_year() -> float:
    """Return the number of seconds per year used by the Fortran code.

    Returns
    -------
    float
        Conversion factor between the model time (years) and seconds.

    """
    return float(uclchemwrap.constants.seconds_per_year)


def abundance_per_monolayer(gas_dust_mass_ratio: float = 100.0) -> float:
    """Return the ice abundance, per H nucleus, that makes up one monolayer.

    Parameters
    ----------
    gas_dust_mass_ratio : float
        Gas-to-dust mass ratio of the model; must equal the ``gas_dust_mass_ratio``
        parameter of the run (default 100).

    Returns
    -------
    float
        ``NUM_SITES_PER_GRAIN / GAS_DUST_DENSITY_RATIO``.

    """
    surface = uclchemwrap.surfacereactions
    gas_dust_density_ratio = (
        4.0
        * np.pi
        * float(surface.grain_radius) ** 3
        * float(surface.grain_density)
        * gas_dust_mass_ratio
        / (3.0 * float(uclchemwrap.constants.amu))
    )
    return float(surface.num_sites_per_grain) / gas_dust_density_ratio


def ice_slab(
    composition: Mapping[str, float],
    thickness: float,
    ice_density: float,
    *,
    site_density: float | None = None,
    surface_layers: float | None = None,
    gas_dust_mass_ratio: float = 100.0,
) -> np.ndarray:
    """Build the starting abundances of a slab of ice.

    Parameters
    ----------
    composition : Mapping[str, float]
        Relative amounts of the ice constituents by number, keyed by species name without
        phase prefix, e.g. ``{"H2O": 10, "CO": 1}``. They are normalised to 1.
    thickness : float
        Thickness of the slab in cm.
    ice_density : float
        Number density of the ice in molecules cm^-3.
    site_density : float | None
        Surface density of sites in cm^-2 used to count the monolayers,
        ``thickness * ice_density / site_density``. Defaults to UCLCHEM's value.
    surface_layers : float | None
        Number of monolayers that form the surface; the rest is bulk. Defaults to UCLCHEM's
        value (2). In a slab nothing accretes, so the surface keeps this size.
    gas_dust_mass_ratio : float
        Must equal the ``gas_dust_mass_ratio`` parameter of the run (default 100).

    Returns
    -------
    np.ndarray
        Abundances of all species of the network, to pass as ``starting_chemistry``.

    Raises
    ------
    ValueError
        If the composition is empty or not positive, a constituent has no surface or bulk
        species in the network, or the slab is not thicker than its surface.

    """
    surface = uclchemwrap.surfacereactions
    if site_density is None:
        site_density = float(surface.surface_site_density)
    if surface_layers is None:
        surface_layers = float(surface.num_monolayers_is_surface)

    total = float(sum(composition.values()))
    if not composition or total <= 0.0 or min(composition.values()) < 0.0:
        msg = "composition must hold at least one positive amount and no negative ones"
        raise ValueError(msg)

    layers = monolayers(thickness, ice_density, site_density)
    if layers <= surface_layers:
        msg = f"the slab has {layers:.2f} monolayers, not more than its {surface_layers} surface layers"
        raise ValueError(msg)

    names = list(get_species())
    start = np.zeros(len(names))
    per_layer = abundance_per_monolayer(gas_dust_mass_ratio)
    for species, amount in composition.items():
        for prefix, n_layers in (("#", surface_layers), ("@", layers - surface_layers)):
            if prefix + species not in names:
                msg = f"species {prefix + species} is not in the network"
                raise ValueError(msg)
            start[names.index(prefix + species)] = n_layers * per_layer * amount / total
    start[names.index("SURFACE")] = surface_layers * per_layer
    start[names.index("BULK")] = (layers - surface_layers) * per_layer
    start[names.index(_INERT_CARRIER)] = 0.5
    return start


def monolayers(thickness: float, ice_density: float, site_density: float | None = None) -> float:
    """Return the number of monolayers in a slab.

    Parameters
    ----------
    thickness : float
        Thickness of the slab in cm.
    ice_density : float
        Number density of the ice in molecules cm^-3.
    site_density : float | None
        Surface density of sites in cm^-2. Defaults to UCLCHEM's value.

    Returns
    -------
    float
        ``thickness * ice_density / site_density``.

    """
    if site_density is None:
        site_density = float(uclchemwrap.surfacereactions.surface_site_density)
    return thickness * ice_density / site_density


def irradiation_parameters(
    temperature: float,
    *,
    ion_flux: float = 0.0,
    fluence: float | None = None,
    duration: float | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    """Build the parameter dictionary of a slab experiment for :class:`uclchem.model.Cloud`.

    Parameters
    ----------
    temperature : float
        Temperature of the ice in K.
    ion_flux : float
        Flux of energetic ions in cm^-2 s^-1 (``ionFlux``); 0 for no beam.
    fluence : float | None
        Fluence in ions cm^-2 at which to stop. Give this or ``duration``.
    duration : float | None
        Duration of the experiment in s. Give this or ``fluence``.
    **overrides : Any
        Any other model parameters, which take precedence over the defaults set here
        (e.g. ``desorb=True``, ``nondiffusivebulk=True``).

    Returns
    -------
    dict[str, Any]
        Parameters: no freeze-out, cosmic rays, UV or desorption, constant density.

    Raises
    ------
    ValueError
        If not exactly one of ``fluence`` and ``duration`` is given, or a fluence is asked
        for without a flux.

    Notes
    -----
    The model writes output on a fixed grid of times and stops at the last grid point not
    after the requested end, so the final fluence can be somewhat below the one asked for.

    """
    if (fluence is None) == (duration is None):
        msg = "give exactly one of fluence and duration"
        raise ValueError(msg)
    if duration is None:
        if ion_flux <= 0.0:
            msg = "a fluence needs a positive ion_flux"
            raise ValueError(msg)
        duration = fluence / ion_flux
    params: dict[str, Any] = {
        "initialTemp": temperature,
        "initialDens": 1.0e4,
        "finalTime": duration / seconds_per_year(),
        "freefall": False,
        "freezeFactor": 0.0,
        "zeta": 0.0,
        "radfield": 0.0,
        "baseAv": 100.0,
        "desorb": False,
        "thermdesorb": False,
        "ionflux": ion_flux,
    }
    params.update(overrides)
    return params
