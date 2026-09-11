"""Observables for the three-copy SU(3) pair-boson model.

MPS ordering
------------
Each physical rung x contains three consecutive MPS sites:

    site(x, mu) = 3*x + mu,    mu = 0,1,2.

Definitions
-----------
Charge-2e pair correlator:

    C2(x,y) = (1/9) sum_{mu,a}
              < b^\dagger_{x,mu,a} b_{y,mu,a} >.

Charge-4e dimer:

    D_{mu nu,c}
      = (1/sqrt(2)) epsilon_{abc} b_{mu,a} b_{nu,b},

    C4(x,y) = (1/9) sum_{mu<nu,c}
              < D^\dagger_{x,mu nu,c} D_{y,mu nu,c} >.

Charge-6e singlet trimer:

    B_x = (1/sqrt(6)) epsilon_{abc}
          b_{x,0,a} b_{x,1,b} b_{x,2,c},

    C6(x,y) = < B_x^\dagger B_y >.

Local trimer weight:

    w6(x) = < B_x^\dagger B_x >.

Normalized trimer coherence:

    g6(x,y) = C6(x,y) / sqrt[w6(x) w6(y)].

Bulk-averaged correlations
--------------------------
For a fixed separation r,

    Cbar_q(r) = (1/N_r) sum_{i in B_r} C_q(i,i+r),

where both endpoints are required to lie at least ``edge_cut`` physical
rungs away from the open boundaries. The mean is taken on the complex
correlator itself; only afterwards should one take an absolute value for
plotting.

The returned ``std`` and ``sem`` quantify spatial variation among the
different bulk origins. They are NOT Monte Carlo statistical errors.
"""

from __future__ import annotations

import itertools
import numpy as np

N_COPIES = 3
N_FLAVORS = 3


# ============================================================================
# Geometry helpers
# ============================================================================

def physical_length(psi) -> int:
    if psi.L % N_COPIES != 0:
        raise ValueError(
            f"MPS length {psi.L} is not divisible by {N_COPIES}; "
            "expected three MPS sites per physical rung."
        )
    return psi.L // N_COPIES


def rung_site(x: int, mu: int) -> int:
    if mu not in (0, 1, 2):
        raise ValueError("mu must be 0, 1, or 2.")
    if x < 0:
        raise ValueError("x must be nonnegative.")
    return 3 * int(x) + int(mu)


def _validate_rung(psi, x: int):
    L = physical_length(psi)
    if not (0 <= x < L):
        raise IndexError(f"rung index x={x} outside 0,...,{L-1}.")


def _validate_pair_of_rungs(psi, x: int, y: int):
    _validate_rung(psi, x)
    _validate_rung(psi, y)
    if x == y:
        raise ValueError(
            "c2/c4/c6 require x != y. "
            "Use trimer_weight() for the local B^dagger B observable."
        )


# ============================================================================
# Algebra helpers
# ============================================================================

def _epsilon3(a: int, b: int, c: int) -> int:
    if len({a, b, c}) < 3:
        return 0
    p = (a, b, c)
    inversions = sum(
        p[i] > p[j]
        for i in range(3)
        for j in range(i + 1, 3)
    )
    return -1 if inversions % 2 else 1


def _permutation_sign(p) -> int:
    inversions = sum(
        p[i] > p[j]
        for i in range(len(p))
        for j in range(i + 1, len(p))
    )
    return -1 if inversions % 2 else 1


def _expectation_value_term(psi, term):
    term_sorted = sorted(term, key=lambda item: item[1])
    return psi.expectation_value_term(term_sorted)


def _ensure_transition_operators(psi):
    r"""Register neutral local operators Xab = b_a^\dagger b_b = |a><b|."""
    for site in psi.sites:
        for a in range(1, 4):
            for b in range(1, 4):
                name = f"X{a}{b}"
                if name in site.opnames:
                    continue
                Bd = site.get_op(f"Bd{a}").to_ndarray()
                B = site.get_op(f"B{b}").to_ndarray()
                X = Bd @ B
                site.add_op(name, X, hc=False)
        site.test_sanity()


# ============================================================================
# Density observables
# ============================================================================

def local_pair_densities(psi) -> np.ndarray:
    return np.asarray(psi.expectation_value("N"))


def rung_pair_densities(psi) -> np.ndarray:
    n_local = local_pair_densities(psi)
    L = physical_length(psi)
    return n_local.reshape(L, N_COPIES).sum(axis=1)


# ============================================================================
# Charge-2e correlation
# ============================================================================

def c2(psi, x: int, y: int, average: bool = True) -> complex:
    _validate_pair_of_rungs(psi, x, y)
    value = 0.0 + 0.0j

    for mu in range(N_COPIES):
        ix = rung_site(x, mu)
        iy = rung_site(y, mu)
        for a in range(1, N_FLAVORS + 1):
            value += _expectation_value_term(
                psi,
                [(f"Bd{a}", ix), (f"B{a}", iy)],
            )

    if average:
        value /= (N_COPIES * N_FLAVORS)

    return complex(value)


# ============================================================================
# Charge-4e correlation
# ============================================================================

def c4(psi, x: int, y: int, average: bool = True) -> complex:
    _validate_pair_of_rungs(psi, x, y)
    value = 0.0 + 0.0j

    for mu, nu in ((0, 1), (0, 2), (1, 2)):
        ix_mu = rung_site(x, mu)
        ix_nu = rung_site(x, nu)
        iy_mu = rung_site(y, mu)
        iy_nu = rung_site(y, nu)

        for c in range(3):
            channel = 0.0 + 0.0j

            for a in range(3):
                for b in range(3):
                    eps_left = _epsilon3(a, b, c)
                    if eps_left == 0:
                        continue

                    for ap in range(3):
                        for bp in range(3):
                            eps_right = _epsilon3(ap, bp, c)
                            if eps_right == 0:
                                continue

                            coeff = 0.5 * eps_left * eps_right

                            channel += coeff * _expectation_value_term(
                                psi,
                                [
                                    (f"Bd{a+1}", ix_mu),
                                    (f"Bd{b+1}", ix_nu),
                                    (f"B{ap+1}", iy_mu),
                                    (f"B{bp+1}", iy_nu),
                                ],
                            )

            value += channel

    if average:
        value /= 9.0

    return complex(value)


# ============================================================================
# Charge-6e correlation
# ============================================================================

def c6(psi, x: int, y: int) -> complex:
    _validate_pair_of_rungs(psi, x, y)
    value = 0.0 + 0.0j
    perms = list(itertools.permutations(range(3)))

    for p in perms:
        sign_p = _permutation_sign(p)
        for q in perms:
            sign_q = _permutation_sign(q)
            coeff = sign_p * sign_q / 6.0

            value += coeff * _expectation_value_term(
                psi,
                [
                    (f"Bd{p[0]+1}", rung_site(x, 0)),
                    (f"Bd{p[1]+1}", rung_site(x, 1)),
                    (f"Bd{p[2]+1}", rung_site(x, 2)),
                    (f"B{q[0]+1}", rung_site(y, 0)),
                    (f"B{q[1]+1}", rung_site(y, 1)),
                    (f"B{q[2]+1}", rung_site(y, 2)),
                ],
            )

    return complex(value)


# ============================================================================
# Local charge-6e singlet weight
# ============================================================================

def trimer_weight(psi, x: int) -> float:
    _validate_rung(psi, x)
    _ensure_transition_operators(psi)

    value = 0.0 + 0.0j
    perms = list(itertools.permutations(range(3)))

    for p in perms:
        sign_p = _permutation_sign(p)
        for q in perms:
            sign_q = _permutation_sign(q)
            coeff = sign_p * sign_q / 6.0

            value += coeff * _expectation_value_term(
                psi,
                [
                    (f"X{p[0]+1}{q[0]+1}", rung_site(x, 0)),
                    (f"X{p[1]+1}{q[1]+1}", rung_site(x, 1)),
                    (f"X{p[2]+1}{q[2]+1}", rung_site(x, 2)),
                ],
            )

    value = float(np.real(np.real_if_close(value, tol=1000)))

    if value < 0.0 and value > -1e-12:
        value = 0.0
    if value > 1.0 and value < 1.0 + 1e-12:
        value = 1.0

    return value


def trimer_weight_profile(psi) -> np.ndarray:
    L = physical_length(psi)
    return np.array([trimer_weight(psi, x) for x in range(L)], dtype=float)


# ============================================================================
# Normalized charge-6e coherence
# ============================================================================

def g6(
    psi,
    x: int,
    y: int,
    weight_floor: float = 1e-14,
) -> complex:
    _validate_pair_of_rungs(psi, x, y)

    wx = trimer_weight(psi, x)
    wy = trimer_weight(psi, y)
    denom = np.sqrt(wx * wy)

    if denom <= weight_floor:
        return complex(np.nan)

    return c6(psi, x, y) / denom


# ============================================================================
# Single-origin profile
# ============================================================================

def correlation_profile(
    psi,
    x0: int,
    ys=None,
    include_normalized_6e: bool = True,
):
    L = physical_length(psi)

    if ys is None:
        ys = range(x0 + 1, L)

    ys = np.asarray(list(ys), dtype=int)

    if np.any(ys == x0):
        raise ValueError("ys must not contain x0.")

    C2 = np.array([c2(psi, x0, y) for y in ys], dtype=complex)
    C4 = np.array([c4(psi, x0, y) for y in ys], dtype=complex)
    C6 = np.array([c6(psi, x0, y) for y in ys], dtype=complex)

    result = {
        "r": ys - x0,
        "x": ys,
        "C2": C2,
        "C4": C4,
        "C6": C6,
    }

    if include_normalized_6e:
        W6 = trimer_weight_profile(psi)

        G6 = np.array(
            [
                (
                    C6_i / np.sqrt(W6[x0] * W6[y])
                    if W6[x0] * W6[y] > 1e-28
                    else np.nan + 0.0j
                )
                for y, C6_i in zip(ys, C6)
            ],
            dtype=complex,
        )

        result["W6"] = W6
        result["G6"] = G6

    return result


# ============================================================================
# Bulk-averaged profile
# ============================================================================

def bulk_correlation_profile(
    psi,
    edge_cut: int = 2,
    r_values=None,
    min_pairs: int = 2,
    include_normalized_6e: bool = False,
):
    r"""Return bulk-averaged correlations versus separation.

    For each separation r, allowed origins satisfy

        edge_cut <= i,
        i + r <= L - 1 - edge_cut.

    The function averages the complex correlators themselves:

        Cbar_q(r) = mean_i C_q(i, i+r).

    Returned ``std`` and ``sem`` measure origin-to-origin spatial variation;
    they are not stochastic Monte Carlo error bars.
    """
    L = physical_length(psi)

    edge_cut = int(edge_cut)
    min_pairs = int(min_pairs)

    if edge_cut < 0:
        raise ValueError("edge_cut must be nonnegative.")
    if min_pairs < 1:
        raise ValueError("min_pairs must be at least 1.")
    if 2 * edge_cut >= L:
        raise ValueError(
            f"edge_cut={edge_cut} removes the whole L={L} system."
        )

    if r_values is None:
        candidate_r = range(1, L)
    else:
        candidate_r = [int(r) for r in r_values]

    out_r = []
    out_npairs = []

    C2_mean, C4_mean, C6_mean = [], [], []
    C2_std, C4_std, C6_std = [], [], []
    C2_sem, C4_sem, C6_sem = [], [], []

    if include_normalized_6e:
        G6_mean, G6_std, G6_sem = [], [], []

    for r in candidate_r:
        if r <= 0:
            raise ValueError("All r_values must be positive.")

        origins = list(
            range(
                edge_cut,
                L - edge_cut - r,
            )
        )

        if len(origins) < min_pairs:
            continue

        vals2 = np.array(
            [c2(psi, i, i + r) for i in origins],
            dtype=complex,
        )
        vals4 = np.array(
            [c4(psi, i, i + r) for i in origins],
            dtype=complex,
        )
        vals6 = np.array(
            [c6(psi, i, i + r) for i in origins],
            dtype=complex,
        )

        n = len(origins)

        out_r.append(r)
        out_npairs.append(n)

        for vals, means, stds, sems in (
            (vals2, C2_mean, C2_std, C2_sem),
            (vals4, C4_mean, C4_std, C4_sem),
            (vals6, C6_mean, C6_std, C6_sem),
        ):
            mean = np.mean(vals)
            std = np.std(vals)

            means.append(mean)
            stds.append(float(std))
            sems.append(float(std / np.sqrt(n)))

        if include_normalized_6e:
            vals_g6 = np.array(
                [g6(psi, i, i + r) for i in origins],
                dtype=complex,
            )

            finite = np.isfinite(vals_g6.real) & np.isfinite(vals_g6.imag)
            vals_g6 = vals_g6[finite]

            if len(vals_g6) == 0:
                G6_mean.append(np.nan + 0.0j)
                G6_std.append(np.nan)
                G6_sem.append(np.nan)
            else:
                mean_g6 = np.mean(vals_g6)
                std_g6 = np.std(vals_g6)

                G6_mean.append(mean_g6)
                G6_std.append(float(std_g6))
                G6_sem.append(float(std_g6 / np.sqrt(len(vals_g6))))

    result = {
        "r": np.asarray(out_r, dtype=int),
        "npairs": np.asarray(out_npairs, dtype=int),

        "C2_mean": np.asarray(C2_mean, dtype=complex),
        "C4_mean": np.asarray(C4_mean, dtype=complex),
        "C6_mean": np.asarray(C6_mean, dtype=complex),

        "C2_std": np.asarray(C2_std, dtype=float),
        "C4_std": np.asarray(C4_std, dtype=float),
        "C6_std": np.asarray(C6_std, dtype=float),

        "C2_sem": np.asarray(C2_sem, dtype=float),
        "C4_sem": np.asarray(C4_sem, dtype=float),
        "C6_sem": np.asarray(C6_sem, dtype=float),

        "edge_cut": edge_cut,
        "min_pairs": min_pairs,
    }

    if include_normalized_6e:
        result.update(
            {
                "G6_mean": np.asarray(G6_mean, dtype=complex),
                "G6_std": np.asarray(G6_std, dtype=float),
                "G6_sem": np.asarray(G6_sem, dtype=float),
            }
        )

    return result
