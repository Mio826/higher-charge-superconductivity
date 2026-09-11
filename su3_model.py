"""Three-copy SU(3) pair-boson Hamiltonian in TeNPy.

H = -t_b sum_{<x,x+1>,mu,a}
        (Bd_{x,mu,a} B_{x+1,mu,a} + h.c.)
    -mu_b sum_{x,mu} N_{x,mu}
    +J sum_{x,mu<nu,A} T^A_{x,mu} T^A_{x,nu}

MPS ordering:
    (0,0),(0,1),(0,2),(1,0),(1,1),(1,2),...

conserve=None:
    no-symmetry reference.

conserve="N123":
    exact independent U(1)^3 conservation of copy occupations.
"""

from __future__ import annotations
import numpy as np

from tenpy.models.lattice import Lattice
from tenpy.models.model import CouplingMPOModel

from su3_site import (
    make_n123_charge_info,
    make_su3_pair_site,
)


N_COPIES = 3
N_FLAVORS = 3
N_GENERATORS = 8


class SU3PairModel(CouplingMPOModel):

    def init_sites(self, model_params):
        conserve = model_params.get("conserve", None)

        if conserve is None:
            return tuple(
                make_su3_pair_site(conserve=None)
                for _ in range(N_COPIES)
            )

        if conserve == "N123":
            # IMPORTANT:
            # all three sites receive the SAME global ChargeInfo object.
            chinfo = make_n123_charge_info()

            return tuple(
                make_su3_pair_site(
                    conserve="N123",
                    copy=mu,
                    chinfo=chinfo,
                )
                for mu in range(N_COPIES)
            )

        raise ValueError(
            "conserve must be None or 'N123'."
        )

    def init_lattice(self, model_params):
        L = int(model_params.get("L", 2))
        bc_MPS = model_params.get(
            "bc_MPS",
            "finite",
        )

        if bc_MPS not in ("finite", "infinite"):
            raise ValueError(
                "bc_MPS must be 'finite' or 'infinite'."
            )

        default_bc_x = (
            "open"
            if bc_MPS == "finite"
            else "periodic"
        )

        bc_x = model_params.get(
            "bc_x",
            default_bc_x,
        )

        if bc_MPS == "finite" and bc_x != "open":
            raise ValueError(
                "Finite reference calculations use bc_x='open'."
            )

        unit_cell = list(
            self.init_sites(model_params)
        )

        return Lattice(
            [L],
            unit_cell=unit_cell,
            order="default",
            bc=bc_x,
            bc_MPS=bc_MPS,
            basis=np.array([[1.0]]),
            positions=np.zeros((N_COPIES, 1)),
        )

    def init_terms(self, model_params):
        t_b = float(
            model_params.get("t_b", 1.0)
        )
        J = float(
            model_params.get("J", 1.0)
        )
        mu_b = float(
            model_params.get("mu_b", 0.0)
        )

        # -mu_b N
        for mu in range(N_COPIES):
            self.add_onsite(
                -mu_b,
                mu,
                "N",
                category=f"mu_copy{mu}",
            )

        # leg hopping
        for mu in range(N_COPIES):
            for a in range(
                1,
                N_FLAVORS + 1,
            ):
                self.add_coupling(
                    -t_b,
                    mu,
                    f"Bd{a}",
                    mu,
                    f"B{a}",
                    [1],
                    category=f"hop_fwd_mu{mu}_a{a}",
                )

                self.add_coupling(
                    -t_b,
                    mu,
                    f"Bd{a}",
                    mu,
                    f"B{a}",
                    [-1],
                    category=f"hop_bwd_mu{mu}_a{a}",
                )

        # rung SU(3) exchange
        for mu, nu in (
            (0,1),
            (0,2),
            (1,2),
        ):
            for A in range(
                1,
                N_GENERATORS + 1,
            ):
                self.add_coupling(
                    J,
                    mu,
                    f"T{A}",
                    nu,
                    f"T{A}",
                    [0],
                    category=f"exchange_mu{mu}_mu{nu}_A{A}",
                )


def default_model_params(
    L=2,
    t_b=1.0,
    J=1.0,
    mu_b=0.0,
    conserve=None,
):
    return {
        "L": int(L),
        "t_b": float(t_b),
        "J": float(J),
        "mu_b": float(mu_b),
        "bc_MPS": "finite",
        "bc_x": "open",
        "conserve": conserve,
    }
