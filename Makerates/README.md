# MakeRates

MakeRates is a python script designed to turn simple lists of reactions and species into all the files UCLCHEM needs to run.

## Basic use
Whenever you want to change your network, you simply do the following from the main UCLCHEM directory.

```
cd Makerates
python MakeRates.py
cd ..
pip install .
```

Note the `pip install .`, you must always recompile UCLCHEM after changing the network. 

## User Options
Running the above will just build the default network. In order to tell MakeRates which input files to use, you should edit the file `Makerates/user_settings.yaml`. This has the following contents:

```yaml
#Your list of all species
species_file : inputFiles/default_species.csv

#core reactions from gas phase database
database_reaction_file : inputFiles/umist12-ucledit.csv
database_reaction_type : UMIST

#set of additional reactions: eg grain network
custom_reaction_file : inputFiles/default_grain_network.csv
custom_reaction_type : UCL

# Directory in which to store output. If not included we automatically move
# the files to the uclchem src folder. This is the default behavior.
output_directory : "outputFiles"
```

Our [network documentation](https://uclchem.github.io/docs/network) explains what each of these parameters does as well the required format of each of the files. 

Note the output_directory is not specified by default. In this case, the output files are copied directly to `src/` and `src/fortran_src` so that the new network is incorporated on the next `pip install .`.

## Radiolysis and excited species

A grain network can contain radiolysis reactions (`CRS`) and excited, or suprathermal,
species, written with a trailing `*` (e.g. `#O*`):

```
#O2,CRS,,#O*,#O*,,,1.0,6.81,4.6E-14,,,,
```

The three coefficients of a `CRS` reaction are a branching fraction, the radiochemical
yield G (per 100 eV) and the electronic stopping cross-section (eV cm2). Write them for
the surface species; Makerates copies them to the bulk.

For every excited species Makerates generates

- its relaxation to the ground state (`EXRELAX`), on the surface and in the bulk;
- for surface species, its desorption to the ground-state gas species (`EXDES`), which has
  zero rate unless `excitedDesorptionProbability` is set at run time;
- by default, a reaction for each grain reaction of its ground state, with the same
  products (`EXSOLID`).

To list the reactions of excited species yourself instead, write them as ordinary `LH`
reactions (excited products are allowed) and add to the settings file

```
auto_excited_reactions: False
```

Reactions of or to excited species get no chemical desorption branch, and excited species
always desorb in their ground state. `examples/o2_ice_irradiation/network` is a worked
example.
