# nanosheet-sp

At a channel thickness near 5 nm, electrons in a silicon nanosheet do not follow the classical charge profile at the oxide interface. Quantum confinement moves charge into discrete subbands and changes the gate voltage needed to reach a given carrier density.

This repository solves that problem in one spatial dimension. It couples Schrodinger's equation for the confined electron states with Poisson's equation for the electrostatic potential, iterating until charge and potential agree. A symmetric double-gate geometry makes the calculation small enough to inspect in detail.

The outputs include charge-versus-gate-voltage curves, subband energies, charge densities, band-bending frames, and differential gate-charge capacitance.

## Quantum versus classical charge

In the default undoped, effective-mass model, the quantum calculation shifts the voltage needed to reach two reference sheet densities:

| Sheet density | Quantum-classical voltage shift |
|--:|--:|
| `Ns=10^12 cm^-2` | 33.24 mV |
| `Ns=10^13 cm^-2` | 89.44 mV |

Quantum charge is `17.1%` to `19.8%` below classical charge for `Vg >= 0.34 V`, and `17.1%` to `66.3%` below it over the full default sweep. The differential gate-charge capacitance is approximately 15% lower in inversion. That last quantity is the slope `q*dNs/dVg`, not an independent extraction of a series quantum capacitor.

All 61 gate-bias points converged in both models during the recorded cold regeneration. The [charge and capacitance plot](data/idvg_curves.png) and [band-bending animation](data/band_bending.gif) are committed for inspection without running a GPU.

## Implementation and validation

The serial host solver uses Sturm-sequence bisection for eigenvalues, inverse iteration for eigenvectors, and a Thomas tridiagonal solve. No external eigensolver is used in the numerical path. A HIP-API GPU version assigns one thread block per gate-bias point and is validated through the CUDA shim on an RTX 5060 Laptop.

The committed host/GPU comparison found:

- Quantum sheet charge equal at stored CSV precision.
- Classical sheet charge relative difference at most `3.591e-7`.
- Subband-energy difference at most `1.000e-11 eV`.
- Animation-frame difference at most `1.998e-10` in normalized units.

Additional tests cover analytic infinite-well limits, manufactured Thomas and Poisson solutions, charge normalization, eigenpair residuals, and convergence at every default bias point.

The source also compiles for AMD `gfx942`. AMD runtime correctness and performance have not been measured.

## Build and test

Requires CMake 3.20+, a CUDA toolchain, and Python 3 with NumPy. Plotting and animation also require Matplotlib and Pillow.

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

CTest has three targets: direct solver checks, host/GPU artifact comparison, and a seven-point host sweep against the committed absolute results. The artifact comparison does not regenerate its inputs. [DEMO.md](DEMO.md) gives the complete regeneration and plotting commands.

## Model limits and documentation

This is a 1D effective-mass model with an undoped channel, finite Si/SiO2 barriers, and Boltzmann statistics for the classical comparison. It omits atomistic tight binding, non-parabolicity, strain, transport, and 2D/3D corner effects. The voltage shifts are results of this minimal model, not production-node threshold predictions.

[docs/PHYSICS.md](docs/PHYSICS.md) documents the equations and discretization. [DEMO.md](DEMO.md) records the numerical reproduction and demo outputs.

## Future work

A KPM comparison needs a small Hamiltonian export and an adapter. Validate the exported spectrum against this repository's Sturm reference before comparing density-of-states results.
