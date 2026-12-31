"""3D FEniCSx (dolfinx) coupled steady-state thermal + linear thermo-elastic FEA
on the conformal OpenCASCADE STEP/MSH water-cooled W-CuCrZr test flange.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import dolfinx
from dolfinx import fem, io
from dolfinx.fem.petsc import LinearProblem
from mpi4py import MPI
import numpy as np
import ufl

from .cad_model import (
    SURF_CHANNEL,
    SURF_HEAT_TOP,
    SURF_MOUNT_BASE,
    VOL_CUCRZR,
    VOL_TUNGSTEN,
)


@dataclass(frozen=True)
class FEAResult:
    q_in_watts: float
    q_out_watts: float
    energy_balance_rel_err: float
    t_max_w_c: float
    t_max_cu_c: float
    t_min_c: float
    vm_p99_w_mpa: float
    vm_p99_cu_mpa: float
    vm_max_mpa: float
    u_max_mm: float


def run_coupled_thermo_mechanical_fea(
    msh_path: Path,
    q_flux_mw_m2: float = 5.0,
    h_conv_w_m2k: float = 25_000.0,
    t_bulk_c: float = 30.0,
    t_ref_c: float = 20.0,
    plot_path: Path | None = None,
) -> FEAResult:
    """Solve 3D steady heat conduction followed by one-way coupled thermo-elasticity.

    Mesh coordinates in `msh_path` are in mm and are scaled to meters in-place.
    """
    msh_data = io.gmsh.read_from_msh(str(msh_path), MPI.COMM_WORLD, gdim=3)
    mesh = msh_data.mesh
    cell_tags = msh_data.cell_tags
    facet_tags = msh_data.facet_tags

    # Convert mm -> m for SI PDE assembly
    mesh.geometry.x[:] *= 1e-3

    # DG0 material properties (standard literature values at ~200-400 C)
    Q0 = fem.functionspace(mesh, ("DG", 0))

    def _assign_dg0(val_cu: float, val_w: float) -> fem.Function:
        fn = fem.Function(Q0)
        cu_cells = cell_tags.find(VOL_CUCRZR)
        w_cells = cell_tags.find(VOL_TUNGSTEN)
        fn.x.array[cu_cells] = val_cu
        fn.x.array[w_cells] = val_w
        return fn

    k_th = _assign_dg0(320.0, 140.0)         # W/(m*K)
    E_mod = _assign_dg0(128e9, 400e9)        # Pa
    nu = _assign_dg0(0.33, 0.28)             # -
    alpha = _assign_dg0(16.7e-6, 4.5e-6)     # 1/K

    ds = ufl.Measure("ds", domain=mesh, subdomain_data=facet_tags)

    # ---------------- 1. 3D Steady-State Heat Conduction ----------------
    V_t = fem.functionspace(mesh, ("Lagrange", 1))
    T_trial = ufl.TrialFunction(V_t)
    v_t = ufl.TestFunction(V_t)

    q_flux = fem.Constant(mesh, dolfinx.default_scalar_type(q_flux_mw_m2 * 1e6))
    h_conv = fem.Constant(mesh, dolfinx.default_scalar_type(h_conv_w_m2k))
    t_bulk = fem.Constant(mesh, dolfinx.default_scalar_type(t_bulk_c))

    a_t = (
        ufl.inner(k_th * ufl.grad(T_trial), ufl.grad(v_t)) * ufl.dx
        + h_conv * T_trial * v_t * ds(SURF_CHANNEL)
    )
    L_t = q_flux * v_t * ds(SURF_HEAT_TOP) + h_conv * t_bulk * v_t * ds(SURF_CHANNEL)

    prob_t = LinearProblem(
        a_t,
        L_t,
        petsc_options_prefix="hhf_thermal_",
        petsc_options={"ksp_type": "cg", "pc_type": "hypre", "ksp_rtol": 1e-10},
    )
    T_sol = prob_t.solve()

    q_in = float(fem.assemble_scalar(fem.form(q_flux * ds(SURF_HEAT_TOP))))
    q_out = float(fem.assemble_scalar(fem.form(h_conv * (T_sol - t_bulk) * ds(SURF_CHANNEL))))
    eb_err = abs(q_in - q_out) / max(abs(q_in), 1e-12)

    # Extract per-region temperatures (DG0 cell average for clean material separation)
    T_cell = fem.Function(Q0)
    T_cell.interpolate(T_sol)
    cu_cells = cell_tags.find(VOL_CUCRZR)
    w_cells = cell_tags.find(VOL_TUNGSTEN)
    t_max_w = float(T_sol.x.array.max())
    t_max_cu = float(T_cell.x.array[cu_cells].max())
    t_min = float(T_sol.x.array.min())

    # ---------------- 2. 3D Linear Thermo-Elasticity ----------------
    V_u = fem.functionspace(mesh, ("Lagrange", 1, (3,)))
    u_trial = ufl.TrialFunction(V_u)
    v_u = ufl.TestFunction(V_u)

    mu_lame = E_mod / (2.0 * (1.0 + nu))
    lam_lame = E_mod * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    I3 = ufl.Identity(3)

    def eps(u):
        return ufl.sym(ufl.grad(u))

    def sigma_mech(u):
        return 2.0 * mu_lame * eps(u) + lam_lame * ufl.tr(eps(u)) * I3

    dT = T_sol - fem.Constant(mesh, dolfinx.default_scalar_type(t_ref_c))
    # Thermal stress contribution: -(3*lambda + 2*mu) * alpha * dT * I
    a_u = ufl.inner(sigma_mech(u_trial), eps(v_u)) * ufl.dx
    L_u = ufl.inner((3.0 * lam_lame + 2.0 * mu_lame) * alpha * dT * I3, eps(v_u)) * ufl.dx

    # Realistic flange seating: z=0 constrained vertically (bolt clamp); pin 2 nodes in x,y for rigid-body removal
    base_facets = facet_tags.find(SURF_MOUNT_BASE)
    V_uz, _ = V_u.sub(2).collapse()
    dofs_z = fem.locate_dofs_topological((V_u.sub(2), V_uz), 2, base_facets)
    zero_s = fem.Function(V_uz)
    zero_s.x.array[:] = 0.0
    bcs = [fem.dirichletbc(zero_s, dofs_z, V_u.sub(2))]

    # Remove horizontal rigid-body translation & yaw at two corner points on z=0
    coords = mesh.geometry.x
    p1 = np.argmin((coords[:, 0] + 0.022) ** 2 + (coords[:, 1] + 0.013) ** 2 + coords[:, 2] ** 2)
    p2 = np.argmin((coords[:, 0] - 0.022) ** 2 + (coords[:, 1] + 0.013) ** 2 + coords[:, 2] ** 2)

    def _near(pt):
        return lambda x: (
            (x[0] - pt[0]) ** 2 + (x[1] - pt[1]) ** 2 + (x[2] - pt[2]) ** 2
        ) < 1e-10

    V_ux, _ = V_u.sub(0).collapse()
    V_uy, _ = V_u.sub(1).collapse()
    zero_x, zero_y = fem.Function(V_ux), fem.Function(V_uy)
    zero_x.x.array[:] = 0.0
    zero_y.x.array[:] = 0.0
    d1x = fem.locate_dofs_geometrical((V_u.sub(0), V_ux), _near(coords[p1]))
    d1y = fem.locate_dofs_geometrical((V_u.sub(1), V_uy), _near(coords[p1]))
    d2y = fem.locate_dofs_geometrical((V_u.sub(1), V_uy), _near(coords[p2]))
    bcs.extend([
        fem.dirichletbc(zero_x, d1x, V_u.sub(0)),
        fem.dirichletbc(zero_y, d1y, V_u.sub(1)),
        fem.dirichletbc(zero_y, d2y, V_u.sub(1)),
    ])

    prob_u = LinearProblem(
        a_u,
        L_u,
        bcs=bcs,
        petsc_options_prefix="hhf_elastic_",
        petsc_options={"ksp_type": "cg", "pc_type": "hypre", "ksp_rtol": 1e-9},
    )
    u_sol = prob_u.solve()

    # Compute cell-wise von Mises stress (MPa)
    sig_tot = sigma_mech(u_sol) - (3.0 * lam_lame + 2.0 * mu_lame) * alpha * dT * I3
    s_dev = sig_tot - (1.0 / 3.0) * ufl.tr(sig_tot) * I3
    vm_expr = ufl.sqrt(1.5 * ufl.inner(s_dev, s_dev)) * 1e-6  # MPa
    vm_fn = fem.Function(Q0)
    vm_fn.interpolate(fem.Expression(vm_expr, Q0.element.interpolation_points))

    vm_w = vm_fn.x.array[w_cells]
    vm_cu = vm_fn.x.array[cu_cells]
    u_vec = u_sol.x.array.reshape(-1, 3)
    u_max_mm = float(np.linalg.norm(u_vec, axis=1).max() * 1e3)

    if plot_path is not None:
        _plot_midplane_contours(mesh, T_sol, vm_fn, plot_path)

    return FEAResult(
        q_in_watts=q_in,
        q_out_watts=q_out,
        energy_balance_rel_err=eb_err,
        t_max_w_c=t_max_w,
        t_max_cu_c=t_max_cu,
        t_min_c=t_min,
        vm_p99_w_mpa=float(np.percentile(vm_w, 99)),
        vm_p99_cu_mpa=float(np.percentile(vm_cu, 99)),
        vm_max_mpa=float(vm_fn.x.array.max()),
        u_max_mm=u_max_mm,
    )


def _plot_midplane_contours(
    mesh: dolfinx.mesh.Mesh,
    T_sol: fem.Function,
    vm_fn: fem.Function,
    plot_path: Path,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from dolfinx.geometry import bb_tree, compute_collisions_points, compute_colliding_cells

    # Sample the Y-Z midplane (x = 0) across y in [-20, 20] mm, z in [0, 22] mm
    ny, nz = 120, 80
    ys = np.linspace(-0.020, 0.020, ny)
    zs = np.linspace(0.0, 0.022, nz)
    YY, ZZ = np.meshgrid(ys, zs)
    pts = np.column_stack([np.zeros(YY.size), YY.ravel(), ZZ.ravel()])

    tree = bb_tree(mesh, mesh.topology.dim)
    cand = compute_collisions_points(tree, pts)
    cells = compute_colliding_cells(mesh, cand, pts)

    t_grid = np.full(YY.size, np.nan)
    vm_grid = np.full(YY.size, np.nan)
    valid_idx, valid_pts, valid_cells = [], [], []
    for i in range(len(pts)):
        links = cells.links(i)
        if len(links) > 0:
            valid_idx.append(i)
            valid_pts.append(pts[i])
            valid_cells.append(links[0])

    if valid_idx:
        vp = np.asarray(valid_pts, dtype=np.float64)
        vc = np.asarray(valid_cells, dtype=np.int32)
        t_vals = T_sol.eval(vp, vc).ravel()
        vm_vals = vm_fn.eval(vp, vc).ravel()
        t_grid[valid_idx] = t_vals
        vm_grid[valid_idx] = vm_vals

    T_img = t_grid.reshape(YY.shape)
    VM_img = vm_grid.reshape(YY.shape)

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
    im0 = axes[0].contourf(YY * 1e3, ZZ * 1e3, T_img, levels=20, cmap="inferno")
    axes[0].axhline(16.0, color="white", ls="--", lw=1.0, alpha=0.85, label="W–Cu interface")
    fig.colorbar(im0, ax=axes[0], shrink=0.72, pad=0.03, label="Temperature (°C)")
    axes[0].set_title("Midplane (x = 0) Steady-State Temp. (5 MW/m²)", fontsize=10)
    axes[0].set_xlabel("Y (mm)")
    axes[0].set_ylabel("Z (mm)")
    axes[0].set_aspect("equal")
    axes[0].legend(loc="lower right", fontsize=8)

    vmax = np.nanpercentile(VM_img, 99)
    im1 = axes[1].contourf(YY * 1e3, ZZ * 1e3, np.clip(VM_img, 0, vmax), levels=20, cmap="viridis")
    axes[1].axhline(16.0, color="white", ls="--", lw=1.0, alpha=0.85, label="W–Cu interface")
    fig.colorbar(im1, ax=axes[1], shrink=0.72, pad=0.03, label="von Mises Stress (MPa, P99 cap)")
    axes[1].set_title("Midplane (x = 0) CTE-Mismatch von Mises Stress", fontsize=10)
    axes[1].set_xlabel("Y (mm)")
    axes[1].set_ylabel("Z (mm)")
    axes[1].set_aspect("equal")
    axes[1].legend(loc="lower right", fontsize=8)

    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=160)
    plt.close(fig)
