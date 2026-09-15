r"""Reference classical Monte Carlo for the 2D U(3) order-parameter model.

Model
-----
On an L x L square lattice with periodic boundary conditions, each site
carries U_i in U(3),

    H = -K_M sum_<ij> Re Tr(U_i^\dagger U_j)
        -K_6 sum_<ij> Re det(U_i^\dagger U_j).

The determinant phase theta_i = arg det(U_i) is the charge-6e phase.
The first term couples the full matrix order parameter; the second gives
an independent stiffness to the determinant channel.

Algorithm
---------
Metropolis sampling with two symmetric local proposals per lattice site:

1. U(1) move:
       U_i -> exp(i delta/3) U_i,
   so det(U_i) -> exp(i delta) det(U_i).

2. SU(3) move:
   an embedded random SU(2) rotation acting on a randomly selected pair
   of rows. The determinant is exactly unchanged.

A "sweep" attempts N=L^2 U(1) moves and N SU(3) moves.

This file is intended as a transparent correctness-first reference
implementation. It uses only NumPy. A later production version can JIT
compile the inner sweep without changing the physics conventions.
"""

from __future__ import annotations

import numpy as np


_TWO_PI = 2.0 * np.pi
_PAIRS = ((0, 1), (0, 2), (1, 2))


# ============================================================================
# Linear-algebra helpers
# ============================================================================

def random_unitary(rng: np.random.Generator) -> np.ndarray:
    """Return a Haar-random 3x3 unitary matrix via complex QR."""
    z = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    q, r = np.linalg.qr(z)

    d = np.diag(r)
    phases = np.ones(3, dtype=complex)
    nz = np.abs(d) > 0.0
    phases[nz] = d[nz] / np.abs(d[nz])

    # Q -> Q Lambda makes diag(Lambda^\dagger R) real and positive.
    q = q * phases
    return q


def apply_u1(U: np.ndarray, delta: float) -> np.ndarray:
    """Apply a determinant-phase update with det phase change delta."""
    return np.exp(1j * delta / 3.0) * U


def apply_embedded_su2(
    U: np.ndarray,
    a: int,
    b: int,
    theta: float,
    phi: float,
) -> np.ndarray:
    """Left-multiply U by an SU(2) rotation embedded in rows a,b.

    The active 2x2 block is

        [[ cos(theta),  exp(+i phi) sin(theta)],
         [-exp(-i phi) sin(theta), cos(theta)]],

    which is unitary with determinant +1.
    """
    if a == b or a not in (0, 1, 2) or b not in (0, 1, 2):
        raise ValueError("a,b must be distinct elements of {0,1,2}.")

    c = np.cos(theta)
    s = np.sin(theta)
    ep = np.exp(1j * phi)

    out = U.copy()
    row_a = U[a].copy()
    row_b = U[b].copy()

    out[a] = c * row_a + s * ep * row_b
    out[b] = -s * np.conjugate(ep) * row_a + c * row_b

    return out


def wrap_angle(x):
    """Wrap angle(s) to [-pi, pi)."""
    return (x + np.pi) % _TWO_PI - np.pi


# ============================================================================
# Energy
# ============================================================================

def bond_energy(
    Ui: np.ndarray,
    det_i: complex,
    Uj: np.ndarray,
    det_j: complex,
    K_M: float,
    K_6: float,
) -> float:
    """Energy of one undirected nearest-neighbor bond."""
    overlap = np.vdot(Ui, Uj)  # Tr(Ui^\dagger Uj)
    det_overlap = np.conjugate(det_i) * det_j

    return float(
        -K_M * np.real(overlap)
        -K_6 * np.real(det_overlap)
    )


def full_energy(
    U: np.ndarray,
    detU: np.ndarray,
    K_M: float,
    K_6: float,
) -> float:
    """Total energy; each +x and +y bond is counted once."""
    L = U.shape[0]
    E = 0.0

    for x in range(L):
        for y in range(L):
            E += bond_energy(
                U[x, y],
                detU[x, y],
                U[(x + 1) % L, y],
                detU[(x + 1) % L, y],
                K_M,
                K_6,
            )
            E += bond_energy(
                U[x, y],
                detU[x, y],
                U[x, (y + 1) % L],
                detU[x, (y + 1) % L],
                K_M,
                K_6,
            )

    return float(E)


def local_incident_energy(
    U: np.ndarray,
    detU: np.ndarray,
    x: int,
    y: int,
    Uxy: np.ndarray,
    det_xy: complex,
    K_M: float,
    K_6: float,
) -> float:
    """Sum of the four bonds incident on site (x,y).

    This is used only in energy differences, so each affected bond is
    included exactly once in old and new local energies.
    """
    L = U.shape[0]
    E = 0.0

    neighbors = (
        ((x + 1) % L, y),
        ((x - 1) % L, y),
        (x, (y + 1) % L),
        (x, (y - 1) % L),
    )

    for xn, yn in neighbors:
        E += bond_energy(
            Uxy,
            det_xy,
            U[xn, yn],
            detU[xn, yn],
            K_M,
            K_6,
        )

    return float(E)


# ============================================================================
# Monte Carlo state
# ============================================================================

class U3MonteCarlo:
    """Metropolis sampler for the square-lattice U(3) model."""

    def __init__(
        self,
        L: int,
        K_M: float,
        K_6: float,
        T: float,
        seed: int = 0,
        init: str = "hot",
        step_u1: float = 1.0,
        step_su3: float = 1.0,
    ):
        if L < 2:
            raise ValueError("L must be at least 2.")
        if T <= 0.0:
            raise ValueError("Classical Monte Carlo requires T > 0.")
        if step_u1 <= 0.0 or step_su3 <= 0.0:
            raise ValueError("Proposal step sizes must be positive.")

        self.L = int(L)
        self.K_M = float(K_M)
        self.K_6 = float(K_6)
        self.T = float(T)
        self.beta = 1.0 / self.T

        self.step_u1 = float(step_u1)
        self.step_su3 = float(step_su3)

        self.rng = np.random.default_rng(seed)

        self.U = np.empty(
            (self.L, self.L, 3, 3),
            dtype=complex,
        )
        self.detU = np.empty(
            (self.L, self.L),
            dtype=complex,
        )

        if init == "cold":
            self.U[:] = np.eye(3, dtype=complex)
            self.detU[:] = 1.0 + 0.0j

        elif init == "hot":
            for x in range(self.L):
                for y in range(self.L):
                    u = random_unitary(self.rng)
                    self.U[x, y] = u
                    self.detU[x, y] = np.linalg.det(u)

        else:
            raise ValueError("init must be 'hot' or 'cold'.")

    @property
    def N(self) -> int:
        return self.L * self.L

    def set_temperature(self, T: float):
        if T <= 0.0:
            raise ValueError("T must be positive.")
        self.T = float(T)
        self.beta = 1.0 / self.T

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def total_energy(self) -> float:
        return full_energy(
            self.U,
            self.detU,
            self.K_M,
            self.K_6,
        )

    def energy_per_site(self) -> float:
        return self.total_energy() / self.N

    def max_unitarity_error(self) -> float:
        I = np.eye(3, dtype=complex)
        err = 0.0

        for x in range(self.L):
            for y in range(self.L):
                err = max(
                    err,
                    np.linalg.norm(
                        self.U[x, y].conj().T @ self.U[x, y] - I
                    ),
                )

        return float(err)

    def determinant_cache_error(self) -> float:
        err = 0.0

        for x in range(self.L):
            for y in range(self.L):
                err = max(
                    err,
                    abs(
                        np.linalg.det(self.U[x, y])
                        - self.detU[x, y]
                    ),
                )

        return float(err)

    def reunitarize(self):
        """Project tiny floating-point drift back onto U(3)."""
        for x in range(self.L):
            for y in range(self.L):
                u, _, vh = np.linalg.svd(
                    self.U[x, y],
                    full_matrices=False,
                )
                self.U[x, y] = u @ vh
                self.detU[x, y] = np.linalg.det(
                    self.U[x, y]
                )

    # ------------------------------------------------------------------
    # Local Metropolis updates
    # ------------------------------------------------------------------

    def _delta_energy(
        self,
        x: int,
        y: int,
        Unew: np.ndarray,
        det_new: complex,
    ) -> float:
        Uold = self.U[x, y]
        det_old = self.detU[x, y]

        E_old = local_incident_energy(
            self.U,
            self.detU,
            x,
            y,
            Uold,
            det_old,
            self.K_M,
            self.K_6,
        )

        E_new = local_incident_energy(
            self.U,
            self.detU,
            x,
            y,
            Unew,
            det_new,
            self.K_M,
            self.K_6,
        )

        return float(E_new - E_old)

    def _metropolis_accept(self, dE: float) -> bool:
        if dE <= 0.0:
            return True

        return bool(
            self.rng.random()
            < np.exp(-self.beta * dE)
        )

    def attempt_u1(self, x: int, y: int) -> bool:
        """Attempt U_i -> exp(i delta/3) U_i."""
        delta = self.rng.uniform(
            -self.step_u1,
            self.step_u1,
        )

        phase = np.exp(1j * delta / 3.0)
        det_phase = np.exp(1j * delta)

        Unew = phase * self.U[x, y]
        det_new = det_phase * self.detU[x, y]

        dE = self._delta_energy(
            x,
            y,
            Unew,
            det_new,
        )

        if self._metropolis_accept(dE):
            self.U[x, y] = Unew
            self.detU[x, y] = det_new
            return True

        return False

    def attempt_su3(self, x: int, y: int) -> bool:
        """Attempt a determinant-preserving embedded SU(2) rotation."""
        a, b = _PAIRS[
            int(self.rng.integers(3))
        ]

        theta = self.rng.uniform(
            -self.step_su3,
            self.step_su3,
        )
        phi = self.rng.uniform(
            0.0,
            _TWO_PI,
        )

        Unew = apply_embedded_su2(
            self.U[x, y],
            a,
            b,
            theta,
            phi,
        )

        det_new = self.detU[x, y]

        dE = self._delta_energy(
            x,
            y,
            Unew,
            det_new,
        )

        if self._metropolis_accept(dE):
            self.U[x, y] = Unew
            # determinant is exactly unchanged by the SU(2) move
            return True

        return False

    def sweep(self):
        """Attempt N U(1) updates and N SU(3) updates.

        Returns
        -------
        dict
            Acceptance fractions for the two proposal sectors.
        """
        n_acc_u1 = 0
        n_acc_su3 = 0

        for idx in self.rng.permutation(self.N):
            x = idx // self.L
            y = idx % self.L
            n_acc_u1 += self.attempt_u1(x, y)

        for idx in self.rng.permutation(self.N):
            x = idx // self.L
            y = idx % self.L
            n_acc_su3 += self.attempt_su3(x, y)

        return {
            "u1": n_acc_u1 / self.N,
            "su3": n_acc_su3 / self.N,
        }

    # ------------------------------------------------------------------
    # Observables on one configuration
    # ------------------------------------------------------------------

    def axis_correlations(self, r_values=None):
        r"""Spatially averaged correlations along x and y axes.

        Normalizations are chosen so that an exactly ordered U_i=U_0
        configuration has

            C2(r)   = 1,
            C6(r)   = 1,
            Cadj(r) = 1.

        C2:
            (1/3) Tr(U_i^\dagger U_j)

        C6:
            det(U_i^\dagger U_j)

        Cadj:
            (|Tr(U_i^\dagger U_j)|^2 - 1)/8

        The last quantity is center-blind and probes SU(3) orientation.
        """
        if r_values is None:
            r_values = range(
                1,
                self.L // 2 + 1,
            )

        r_values = np.asarray(
            list(r_values),
            dtype=int,
        )

        C2 = np.zeros(
            len(r_values),
            dtype=complex,
        )
        C6 = np.zeros(
            len(r_values),
            dtype=complex,
        )
        Cadj = np.zeros(
            len(r_values),
            dtype=float,
        )

        for ir, r in enumerate(r_values):
            if r <= 0:
                raise ValueError(
                    "All separations must be positive."
                )

            n = 0

            for x in range(self.L):
                for y in range(self.L):
                    Ui = self.U[x, y]
                    det_i = self.detU[x, y]

                    targets = (
                        ((x + r) % self.L, y),
                        (x, (y + r) % self.L),
                    )

                    for xn, yn in targets:
                        Uj = self.U[xn, yn]
                        det_j = self.detU[xn, yn]

                        tr = np.vdot(Ui, Uj)

                        C2[ir] += tr / 3.0
                        C6[ir] += (
                            np.conjugate(det_i)
                            * det_j
                        )
                        Cadj[ir] += (
                            abs(tr) ** 2 - 1.0
                        ) / 8.0

                        n += 1

            C2[ir] /= n
            C6[ir] /= n
            Cadj[ir] /= n

        return {
            "r": r_values,
            "C2": C2,
            "C6": C6,
            "Cadj": Cadj,
        }

    def twist_components(self, axis: int = 0):
        r"""Return first and second derivatives under determinant twist.

        We twist the determinant phase theta by A across every positive
        bond in the selected direction. Since U=e^{i theta/3} S,

            Tr(U_i^\dagger U_j) -> e^{i A/3} Tr(...),
            det(U_i^\dagger U_j) -> e^{i A} det(...).

        Thus
            J = dH/dA,
            K = d^2 H/dA^2

        are returned. The helicity modulus requires an ensemble average:
            Upsilon_6 = [<K> - beta Var(J)] / N.
        """
        if axis not in (0, 1):
            raise ValueError("axis must be 0 (x) or 1 (y).")

        current = 0.0
        curvature = 0.0

        for x in range(self.L):
            for y in range(self.L):
                if axis == 0:
                    xn, yn = (x + 1) % self.L, y
                else:
                    xn, yn = x, (y + 1) % self.L

                tr = np.vdot(
                    self.U[x, y],
                    self.U[xn, yn],
                )

                det_rel = (
                    np.conjugate(self.detU[x, y])
                    * self.detU[xn, yn]
                )

                current += (
                    self.K_M / 3.0 * np.imag(tr)
                    + self.K_6 * np.imag(det_rel)
                )

                curvature += (
                    self.K_M / 9.0 * np.real(tr)
                    + self.K_6 * np.real(det_rel)
                )

        return float(current), float(curvature)

    def vortex_density(self) -> float:
        r"""Absolute vortex density of theta_i = arg det(U_i)."""
        theta = np.angle(self.detU)
        total = 0.0

        for x in range(self.L):
            for y in range(self.L):
                t0 = theta[x, y]
                t1 = theta[(x + 1) % self.L, y]
                t2 = theta[
                    (x + 1) % self.L,
                    (y + 1) % self.L,
                ]
                t3 = theta[x, (y + 1) % self.L]

                winding = (
                    wrap_angle(t1 - t0)
                    + wrap_angle(t2 - t1)
                    + wrap_angle(t3 - t2)
                    + wrap_angle(t0 - t3)
                ) / _TWO_PI

                total += abs(
                    int(np.rint(winding))
                )

        return float(total / self.N)


# ============================================================================
# Thermalization and sampling
# ============================================================================

def thermalize(
    mc: U3MonteCarlo,
    n_sweeps: int = 1000,
    adapt_every: int = 50,
    target_acceptance: float = 0.5,
    adapt_rate: float = 0.5,
    reunitarize_every: int = 500,
):
    """Thermalize and adapt proposal widths.

    Adaptation is performed only here, never during production sampling,
    so the measurement Markov chain uses a fixed transition kernel.
    """
    if not (0.0 < target_acceptance < 1.0):
        raise ValueError(
            "target_acceptance must lie in (0,1)."
        )

    acc_u1 = []
    acc_su3 = []

    for sweep in range(n_sweeps):
        acc = mc.sweep()

        acc_u1.append(acc["u1"])
        acc_su3.append(acc["su3"])

        if (sweep + 1) % adapt_every == 0:
            a1 = np.mean(
                acc_u1[-adapt_every:]
            )
            a3 = np.mean(
                acc_su3[-adapt_every:]
            )

            mc.step_u1 *= np.exp(
                adapt_rate
                * (a1 - target_acceptance)
            )
            mc.step_su3 *= np.exp(
                adapt_rate
                * (a3 - target_acceptance)
            )

            mc.step_u1 = float(
                np.clip(
                    mc.step_u1,
                    0.03,
                    np.pi,
                )
            )
            mc.step_su3 = float(
                np.clip(
                    mc.step_su3,
                    0.03,
                    np.pi,
                )
            )

        if (
            reunitarize_every
            and (sweep + 1) % reunitarize_every == 0
        ):
            mc.reunitarize()

    tail = min(500, n_sweeps)

    return {
        "acceptance_u1": float(
            np.mean(acc_u1[-tail:])
        ),
        "acceptance_su3": float(
            np.mean(acc_su3[-tail:])
        ),
        "step_u1": mc.step_u1,
        "step_su3": mc.step_su3,
        "unitarity_error": mc.max_unitarity_error(),
        "det_cache_error": mc.determinant_cache_error(),
    }


def _complex_block_sem(values, block_size: int):
    """Blocking estimate of SEM, allowing complex samples."""
    values = np.asarray(values)

    n_blocks = len(values) // block_size

    if n_blocks < 2:
        return np.nan

    trimmed = values[
        : n_blocks * block_size
    ]

    blocks = trimmed.reshape(
        n_blocks,
        block_size,
        *values.shape[1:],
    ).mean(axis=1)

    mean = blocks.mean(axis=0)

    return np.sqrt(
        np.sum(
            np.abs(blocks - mean) ** 2,
            axis=0,
        )
        / (
            n_blocks
            * (n_blocks - 1)
        )
    )


def sample(
    mc: U3MonteCarlo,
    n_sweeps: int = 2000,
    measure_every: int = 5,
    r_values=None,
    block_size: int = 10,
    reunitarize_every: int = 500,
):
    """Production sampling with fixed proposal widths.

    ``block_size`` is measured in stored measurements, not sweeps.
    Returned SEMs are blocking estimates to reduce the impact of
    autocorrelation.
    """
    if r_values is None:
        r_values = range(
            1,
            mc.L // 2 + 1,
        )

    r_values = np.asarray(
        list(r_values),
        dtype=int,
    )

    energy = []
    vortex = []

    Jx = []
    Kx = []
    Jy = []
    Ky = []

    C2 = []
    C6 = []
    Cadj = []

    acc_u1 = []
    acc_su3 = []

    for sweep in range(n_sweeps):
        acc = mc.sweep()

        acc_u1.append(acc["u1"])
        acc_su3.append(acc["su3"])

        if (
            reunitarize_every
            and (sweep + 1) % reunitarize_every == 0
        ):
            mc.reunitarize()

        if sweep % measure_every != 0:
            continue

        energy.append(
            mc.energy_per_site()
        )
        vortex.append(
            mc.vortex_density()
        )

        j, k = mc.twist_components(axis=0)
        Jx.append(j)
        Kx.append(k)

        j, k = mc.twist_components(axis=1)
        Jy.append(j)
        Ky.append(k)

        corr = mc.axis_correlations(
            r_values
        )
        C2.append(corr["C2"])
        C6.append(corr["C6"])
        Cadj.append(corr["Cadj"])

    energy = np.asarray(energy)
    vortex = np.asarray(vortex)

    Jx = np.asarray(Jx)
    Kx = np.asarray(Kx)
    Jy = np.asarray(Jy)
    Ky = np.asarray(Ky)

    C2 = np.asarray(C2)
    C6 = np.asarray(C6)
    Cadj = np.asarray(Cadj)

    def helicity(J, K):
        return (
            np.mean(K)
            - mc.beta
            * (
                np.mean(J ** 2)
                - np.mean(J) ** 2
            )
        ) / mc.N

    upsilon_x = helicity(
        Jx,
        Kx,
    )
    upsilon_y = helicity(
        Jy,
        Ky,
    )

    result = {
        "T": mc.T,
        "L": mc.L,
        "K_M": mc.K_M,
        "K_6": mc.K_6,

        "energy": float(
            np.mean(energy)
        ),
        "energy_sem": float(
            _complex_block_sem(
                energy,
                block_size,
            )
        ),

        "vortex_density": float(
            np.mean(vortex)
        ),
        "vortex_sem": float(
            _complex_block_sem(
                vortex,
                block_size,
            )
        ),

        "upsilon6_x": float(
            upsilon_x
        ),
        "upsilon6_y": float(
            upsilon_y
        ),
        "upsilon6": float(
            0.5
            * (
                upsilon_x
                + upsilon_y
            )
        ),

        "r": r_values,

        "C2": np.mean(
            C2,
            axis=0,
        ),
        "C6": np.mean(
            C6,
            axis=0,
        ),
        "Cadj": np.mean(
            Cadj,
            axis=0,
        ),

        "C2_sem": _complex_block_sem(
            C2,
            block_size,
        ),
        "C6_sem": _complex_block_sem(
            C6,
            block_size,
        ),
        "Cadj_sem": _complex_block_sem(
            Cadj,
            block_size,
        ),

        "acceptance_u1": float(
            np.mean(acc_u1)
        ),
        "acceptance_su3": float(
            np.mean(acc_su3)
        ),

        "step_u1": mc.step_u1,
        "step_su3": mc.step_su3,

        "unitarity_error": mc.max_unitarity_error(),
        "det_cache_error": mc.determinant_cache_error(),

        # Raw scalar series retained for later autocorrelation analysis.
        "_energy_series": energy,
        "_vortex_series": vortex,
        "_Jx_series": Jx,
        "_Kx_series": Kx,
        "_Jy_series": Jy,
        "_Ky_series": Ky,
    }

    return result


# ============================================================================
# Exact benchmark suite
# ============================================================================

def run_exact_benchmarks(
    seed: int = 1234,
    n_deltaE_trials: int = 200,
    verbose: bool = True,
):
    """Run algebraic/exact implementation tests.

    These tests do not rely on Monte Carlo convergence.
    """
    rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    # 1. Haar start / unitarity
    # ------------------------------------------------------------------
    max_unitary = 0.0
    max_det_mod = 0.0

    for _ in range(100):
        U = random_unitary(rng)

        max_unitary = max(
            max_unitary,
            np.linalg.norm(
                U.conj().T @ U
                - np.eye(3)
            ),
        )

        max_det_mod = max(
            max_det_mod,
            abs(
                abs(np.linalg.det(U))
                - 1.0
            ),
        )

    # ------------------------------------------------------------------
    # 2. Proposal reversibility / group constraints
    # ------------------------------------------------------------------
    U0 = random_unitary(rng)

    delta = 0.731
    U1 = apply_u1(U0, delta)
    U2 = apply_u1(U1, -delta)

    u1_inverse_error = np.linalg.norm(
        U2 - U0
    )

    a, b = 0, 2
    theta = 0.413
    phi = 1.117

    U1 = apply_embedded_su2(
        U0,
        a,
        b,
        theta,
        phi,
    )
    U2 = apply_embedded_su2(
        U1,
        a,
        b,
        -theta,
        phi,
    )

    su3_inverse_error = np.linalg.norm(
        U2 - U0
    )

    su3_det_error = abs(
        np.linalg.det(U1)
        - np.linalg.det(U0)
    )

    # ------------------------------------------------------------------
    # 3. Cold-state exact energy
    # ------------------------------------------------------------------
    L = 5
    K_M = 0.73
    K_6 = 1.19

    U = np.tile(
        np.eye(3, dtype=complex),
        (L, L, 1, 1),
    )
    detU = np.ones(
        (L, L),
        dtype=complex,
    )

    E_cold = (
        full_energy(
            U,
            detU,
            K_M,
            K_6,
        )
        / (L * L)
    )

    E_cold_exact = -2.0 * (
        3.0 * K_M
        + K_6
    )

    cold_energy_error = abs(
        E_cold
        - E_cold_exact
    )

    # ------------------------------------------------------------------
    # 4. Local Delta E vs complete Hamiltonian difference
    # ------------------------------------------------------------------
    L = 4
    mc = U3MonteCarlo(
        L=L,
        K_M=0.61,
        K_6=1.07,
        T=0.9,
        seed=seed + 1,
        init="hot",
    )

    max_deltaE_error = 0.0

    for _ in range(n_deltaE_trials):
        x = int(
            rng.integers(L)
        )
        y = int(
            rng.integers(L)
        )

        old_U = mc.U[x, y].copy()
        old_det = mc.detU[x, y]

        # Test a combined deterministic U(1) + SU(3) trial.
        delta = rng.uniform(
            -0.8,
            0.8,
        )
        theta = rng.uniform(
            -0.7,
            0.7,
        )
        phi = rng.uniform(
            0.0,
            _TWO_PI,
        )
        a, b = _PAIRS[
            int(rng.integers(3))
        ]

        new_U = apply_u1(
            apply_embedded_su2(
                old_U,
                a,
                b,
                theta,
                phi,
            ),
            delta,
        )
        new_det = (
            old_det
            * np.exp(1j * delta)
        )

        dE_local = mc._delta_energy(
            x,
            y,
            new_U,
            new_det,
        )

        E_old = mc.total_energy()

        mc.U[x, y] = new_U
        mc.detU[x, y] = new_det

        E_new = mc.total_energy()

        mc.U[x, y] = old_U
        mc.detU[x, y] = old_det

        max_deltaE_error = max(
            max_deltaE_error,
            abs(
                dE_local
                - (E_new - E_old)
            ),
        )

    # ------------------------------------------------------------------
    # 5. K_M=0 exact reduction to square-lattice XY energy
    # ------------------------------------------------------------------
    L = 6
    K_6 = 1.37

    mc_xy = U3MonteCarlo(
        L=L,
        K_M=0.0,
        K_6=K_6,
        T=1.0,
        seed=seed + 2,
        init="hot",
    )

    theta_field = np.angle(
        mc_xy.detU
    )

    E_xy = 0.0

    for x in range(L):
        for y in range(L):
            E_xy += -K_6 * np.cos(
                theta_field[
                    (x + 1) % L,
                    y,
                ]
                - theta_field[x, y]
            )
            E_xy += -K_6 * np.cos(
                theta_field[
                    x,
                    (y + 1) % L,
                ]
                - theta_field[x, y]
            )

    xy_energy_error = abs(
        mc_xy.total_energy()
        - E_xy
    )

    # ------------------------------------------------------------------
    # 6. K_M=0 helicity derivatives equal explicit XY expressions
    # ------------------------------------------------------------------
    J_code, K_code = mc_xy.twist_components(
        axis=0
    )

    J_xy = 0.0
    K_xy = 0.0

    for x in range(L):
        for y in range(L):
            dtheta = (
                theta_field[
                    (x + 1) % L,
                    y,
                ]
                - theta_field[x, y]
            )

            J_xy += (
                K_6
                * np.sin(dtheta)
            )
            K_xy += (
                K_6
                * np.cos(dtheta)
            )

    xy_current_error = abs(
        J_code - J_xy
    )
    xy_curvature_error = abs(
        K_code - K_xy
    )

    results = {
        "max_random_unitarity_error": float(max_unitary),
        "max_random_det_mod_error": float(max_det_mod),
        "u1_inverse_error": float(u1_inverse_error),
        "su3_inverse_error": float(su3_inverse_error),
        "su3_det_error": float(su3_det_error),
        "cold_energy_error": float(cold_energy_error),
        "max_local_deltaE_error": float(max_deltaE_error),
        "xy_energy_error": float(xy_energy_error),
        "xy_current_error": float(xy_current_error),
        "xy_curvature_error": float(xy_curvature_error),
    }

    if verbose:
        print("=== Exact U(3) Monte Carlo benchmarks ===")
        for key, value in results.items():
            print(
                f"{key:34s} = {value:.3e}"
            )

    # Loose enough to be portable, tight enough to catch actual bugs.
    assert max_unitary < 1e-12
    assert max_det_mod < 1e-12
    assert u1_inverse_error < 1e-12
    assert su3_inverse_error < 1e-12
    assert su3_det_error < 1e-12
    assert cold_energy_error < 1e-12
    assert max_deltaE_error < 1e-11
    assert xy_energy_error < 1e-11
    assert xy_current_error < 1e-11
    assert xy_curvature_error < 1e-11

    if verbose:
        print("\nAll exact benchmarks passed.")

    return results
