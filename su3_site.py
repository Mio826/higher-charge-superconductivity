"""Local SU(3) pair-boson site with optional U(1)^3 charge bookkeeping.

Basis:
    |vac>, |1>, |2>, |3> = 1 + 3bar

Reference mode:
    conserve=None

Production symmetry mode:
    conserve="N123", copy=0,1,2

In N123 mode, all three copy sites share the same ChargeInfo
with charge names (N1,N2,N3), while occupied states on copy mu carry
one unit only in the corresponding charge.
"""

from __future__ import annotations
import numpy as np

from tenpy.linalg.charges import ChargeInfo, LegCharge
from tenpy.networks.site import Site


BASIS_LABELS = ["vac", "1", "2", "3"]
LOCAL_DIM = 4


def gell_mann_matrices():
    """Return the eight standard Gell-Mann matrices."""
    lam = []

    lam.append(np.array([[0,1,0],[1,0,0],[0,0,0]], dtype=complex))
    lam.append(np.array([[0,-1j,0],[1j,0,0],[0,0,0]], dtype=complex))
    lam.append(np.array([[1,0,0],[0,-1,0],[0,0,0]], dtype=complex))
    lam.append(np.array([[0,0,1],[0,0,0],[1,0,0]], dtype=complex))
    lam.append(np.array([[0,0,-1j],[0,0,0],[1j,0,0]], dtype=complex))
    lam.append(np.array([[0,0,0],[0,0,1],[0,1,0]], dtype=complex))
    lam.append(np.array([[0,0,0],[0,0,-1j],[0,1j,0]], dtype=complex))
    lam.append(np.diag([1,1,-2]).astype(complex) / np.sqrt(3))

    return lam


def local_operators():
    """Return dense 4x4 local operators in basis [vac,1,2,3]."""
    b = []

    for a in range(3):
        op = np.zeros((LOCAL_DIM, LOCAL_DIM), dtype=complex)
        op[0, a + 1] = 1.0
        b.append(op)

    bd = [op.conj().T for op in b]

    N = np.diag([0,1,1,1]).astype(complex)

    Tfund = [L / 2.0 for L in gell_mann_matrices()]
    Tbar = [-Tf.conj() for Tf in Tfund]

    T = []
    for Ta in Tbar:
        op = np.zeros((LOCAL_DIM, LOCAL_DIM), dtype=complex)
        op[1:, 1:] = Ta
        T.append(op)

    return {
        "b": b,
        "bd": bd,
        "N": N,
        "Tfund": Tfund,
        "Tbar": Tbar,
        "T": T,
    }


def make_n123_charge_info():
    """Return common ChargeInfo for global U(1)^3 = (N1,N2,N3)."""
    return ChargeInfo(
        [1, 1, 1],
        ["N1", "N2", "N3"],
    )


def make_su3_pair_site(
    conserve=None,
    copy=None,
    chinfo=None,
):
    """Create one d=4 SU(3) pair site.

    Parameters
    ----------
    conserve : None or "N123"
        None:
            trivial charge structure; validated reference convention.

        "N123":
            use global U(1)^3 charge bookkeeping.

    copy : int or None
        Required for conserve="N123"; one of 0,1,2.

    chinfo : ChargeInfo or None
        Shared ChargeInfo. In the model, the same object is passed to all
        three copy sites.

    Notes
    -----
    The local basis order remains exactly [vac,1,2,3].
    """
    if conserve not in (None, "N123"):
        raise ValueError("conserve must be None or 'N123'.")

    ops = local_operators()

    if conserve is None:
        leg = LegCharge.from_trivial(LOCAL_DIM)

    else:
        if copy not in (0, 1, 2):
            raise ValueError(
                "For conserve='N123', copy must be 0, 1, or 2."
            )

        if chinfo is None:
            chinfo = make_n123_charge_info()

        qflat = np.zeros((LOCAL_DIM, 3), dtype=int)

        # occupied states |1>,|2>,|3> all carry one pair
        # in the corresponding copy sector.
        qflat[1:, copy] = 1

        leg = LegCharge.from_qflat(
            chinfo,
            qflat,
        )

        # The occupied flavors have identical charges and are contiguous,
        # so bunching merges them into one charge block WITHOUT changing
        # the flat basis order [vac,1,2,3].
        _, leg = leg.bunch()

    site = Site(
        leg,
        state_labels=BASIS_LABELS,
        sort_charge=False,
    )

    site.add_op("N", ops["N"])

    for a in range(3):
        site.add_op(
            f"B{a+1}",
            ops["b"][a],
            hc=False,
        )
        site.add_op(
            f"Bd{a+1}",
            ops["bd"][a],
            hc=False,
        )

    for A in range(8):
        site.add_op(
            f"T{A+1}",
            ops["T"][A],
            hc=False,
        )

    site.test_sanity()
    return site
