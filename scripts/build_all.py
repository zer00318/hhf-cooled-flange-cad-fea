"""Build OpenCASCADE STEP CAD + conformal 3D mesh, ISO-GPS GD&T drawing, and 3D FEniCSx FEA."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hhf_flange import (
    analytical_volumes_mm3,
    build_cad_and_mesh,
    generate_iso_gps_drawing,
    run_coupled_thermo_mechanical_fea,
)


def main() -> None:
    out_dir = ROOT / "outputs"
    fig_dir = ROOT / "figures"

    cad = build_cad_and_mesh(out_dir=out_dir, mesh_size_mm=2.8, mesh_size_interface_mm=1.5)
    exact = analytical_volumes_mm3()
    vol_err_pct = 100.0 * abs(cad["vol_total_mm3"] - exact["total"]) / exact["total"]

    stackup = generate_iso_gps_drawing(
        pdf_path=out_dir / "HHF_Flange_ISO_GPS_Drawing.pdf",
        png_path=fig_dir / "gdt_drawing_preview.png",
        mass_info=cad,
    )

    fea = run_coupled_thermo_mechanical_fea(
        msh_path=Path(cad["msh_path"]),
        q_flux_mw_m2=5.0,
        h_conv_w_m2k=25_000.0,
        t_bulk_c=30.0,
        t_ref_c=20.0,
        plot_path=fig_dir / "fea_thermal_stress.png",
    )

    print("=== HHF COOLED FLANGE CAD + GD&T + 3D FEA SUMMARY ===")
    print(f"CAD Total Volume: {cad['vol_total_mm3']:.2f} mm^3 (analytical {exact['total']:.2f} mm^3, err={vol_err_pct:.4f}%)")
    print(f"Mass: {cad['mass_total_g']:.1f} g (W={cad['mass_tungsten_g']:.1f} g, CuCrZr={cad['mass_cucrzr_g']:.1f} g)")
    print(f"3D Conformal Mesh: {cad['n_nodes']:,} nodes, {cad['n_tets']:,} tetrahedra")
    print(f"M6 GD&T Stackup: WC=+{stackup.worst_case_min_clearance_mm:.3f} mm, RSS=+{stackup.rss_min_clearance_mm:.3f} mm (PASS={stackup.passes_fixed_fastener})")
    print(f"Thermal Energy Balance: Q_in={fea.q_in_watts:.1f} W, Q_out={fea.q_out_watts:.1f} W (rel err={fea.energy_balance_rel_err:.2e})")
    print(f"Temperatures: T_max(W)={fea.t_max_w_c:.1f} C, T_max(CuCrZr)={fea.t_max_cu_c:.1f} C, T_min={fea.t_min_c:.1f} C")
    print(f"Thermo-Elastic Stress: P99(W)={fea.vm_p99_w_mpa:.1f} MPa, P99(CuCrZr)={fea.vm_p99_cu_mpa:.1f} MPa, u_max={fea.u_max_mm:.4f} mm")


if __name__ == "__main__":
    main()
