# Higher-Charge Superconductivity

Research code for studying **primary and vestigial charge-\(6e\) superconductivity** in interacting multicomponent systems.

This repository contains numerical calculations for a three-copy \(SU(3)\) model designed to study how higher-charge superconducting correlations can emerge either from tightly bound charge-\(6e\) objects or as composite descendants of lower-charge pair degrees of freedom.

The current numerical work combines:

- **1D density-matrix renormalization group (DMRG)** calculations of the projected three-copy \(SU(3)\) hard-core boson model.
- **2D classical Monte Carlo** simulations of the long-wavelength \(U(3)\) order-parameter theory.
- Correlation-function, gap, and finite-size diagnostics for charge-\(2e\), charge-\(4e\), and charge-\(6e\) channels.

The project is under active research development.

## Physical setting

The low-energy model contains three distinguishable copies \(\mu=1,2,3\), each carrying an \(SU(3)\) flavor index \(a=1,2,3\).

After projection to the strongly paired sector, the local Hilbert space of each copy is

\[
\mathcal H_{\mathrm{loc}}
=
|0\rangle \oplus \overline{\mathbf 3},
\]

with hard-core charge-\(2e\) pair operators

\[
b^\dagger_{i\mu a}.
\]

The minimal projected Hamiltonian studied numerically has the form

\[
H =
-t_b
\sum_{\langle ij\rangle,\mu,a}
\left(
b^\dagger_{i\mu a} b_{j\mu a}
+\mathrm{h.c.}
\right)
+
J
\sum_{i,\mu<\nu}
\mathbf T_{i\mu}\cdot\mathbf T_{i\nu},
\]

together with the appropriate particle-number constraints.

At strong inter-copy exchange, three charge-\(2e\) constituents can form a local \(SU(3)\)-singlet charge-\(6e\) object,

\[
B_i^\dagger
=
\frac{1}{\sqrt 6}
\epsilon_{abc}
b^\dagger_{i1a}
b^\dagger_{i2b}
b^\dagger_{i3c}.
\]

At weaker exchange, the lower-charge pair fields provide the natural microscopic degrees of freedom, with the charge-\(6e\) singlet appearing as a composite determinant.

The repository is used to investigate these regimes and their dimension- and temperature-dependent infrared behavior.

## Repository contents

### DMRG

`su3_site.py`  
Local Hilbert-space implementation and \(SU(3)\) operators.

`su3_model.py`  
Projected three-copy \(SU(3)\) many-body Hamiltonian.

`observables.py`  
Correlation functions and other observables used in the DMRG calculations.

`DMRG_1D_groundstate_grid.ipynb`  
Ground-state calculations and parameter scans.

`DMRG_1D_gap_grid.ipynb`  
Finite-size and excitation-gap calculations.

`dmrg_groundstate_grid/`  
Saved ground-state calculation outputs.

### Classical Monte Carlo

`u3_mc_production.py`  
Production Monte Carlo implementation for the two-dimensional \(U(3)\) classical model.

`u3_mc_publication.ipynb`  
Analysis and plotting of Monte Carlo observables.

`mc_production_results/`  
Selected simulation outputs used for analysis.

The Monte Carlo calculations probe the separation between the non-Abelian orientational sector and the determinant phase, including charge-\(6e\) correlations and BKT diagnostics.

## Main observables

The numerical calculations include correlation functions in several charge sectors.

Charge-\(2e\):

\[
C_2(i,j)
=
\frac{1}{9}
\sum_{\mu,a}
\left\langle
b^\dagger_{i\mu a}b_{j\mu a}
\right\rangle.
\]

Charge-\(4e\):

\[
C_4(i,j)
=
\frac{1}{9}
\sum_{\mu<\nu,c}
\left\langle
D^\dagger_{i,\mu\nu,c}
D_{j,\mu\nu,c}
\right\rangle,
\]

where

\[
D_{\mu\nu,c}
=
\frac{1}{\sqrt2}
\epsilon_{abc}b_{\mu a}b_{\nu b}.
\]

Charge-\(6e\):

\[
C_6(i,j)
=
\left\langle
B_i^\dagger B_j
\right\rangle.
\]

The classical Monte Carlo calculations additionally measure determinant correlations, non-Abelian orientational correlations, helicity moduli, and determinant-phase vortices.

## Numerical methods

### DMRG

The one-dimensional calculations use finite-system DMRG with open boundary conditions and a three-site MPS unit cell corresponding to the three copies on each physical rung.

The implementation has been benchmarked against exact diagonalization for small systems.

### Classical Monte Carlo

The two-dimensional calculations use local Metropolis updates of a lattice \(U(3)\) field, including both determinant-phase updates and embedded \(SU(2)\subset SU(3)\) orientational updates.

Finite-size correlation functions and helicity-modulus diagnostics are used to study the thermal behavior of the determinant sector.

## Software

The calculations are written in Python and use scientific Python tools together with TeNPy for tensor-network calculations.

Typical dependencies include:

- Python 3
- NumPy
- SciPy
- Matplotlib
- Jupyter
- TeNPy

For reproducibility, an explicit environment or requirements file should be used when running production calculations.

## Research status

This repository accompanies an ongoing theoretical study of higher-charge superconductivity.

The code, analysis notebooks, and numerical datasets may continue to evolve as the microscopic model and finite-size analyses are refined.

Results in this repository should therefore be interpreted together with the corresponding manuscript or research notes once publicly available.

## Reproducibility

The recommended workflow is:

1. Construct and benchmark the local \(SU(3)\) operators.
2. Run the DMRG ground-state or gap calculations.
3. Evaluate charge-\(2e\), charge-\(4e\), and charge-\(6e\) observables.
4. Run the two-dimensional \(U(3)\) Monte Carlo simulations.
5. Analyze finite-size correlation functions and BKT diagnostics using the supplied notebooks.

Large production datasets are not necessarily intended to be regenerated during a quick test run.

## Citation

A citation to the corresponding manuscript will be added when the work becomes publicly available.

## Contact

For questions about the code or calculations, please open a GitHub issue.