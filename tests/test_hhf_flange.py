"""Verification tests for OpenCASCADE CAD geometry, ISO-GPS stackup, and 3D FEniCSx thermo-mechanical FEA."""

from __future__ import annotations

from pathlib import Path

import pytest

from hhf_flange import (
    analytical_volumes_mm3,
    build_cad_and_mesh,
    generate_iso_gps_drawing,
    m6_fastener_tolerance_stackup,
    run_coupled_thermo_mechanical_fea,
)


def test_m6_fastener_stackup_passes():
    s = m6_fastener_tolerance_stackup()
    assert s.passes_fixed_fastener
    assert s.worst_case_min_clearance_mm > 0.10
    assert s.rss_min_clearance_mm > s.worst_case_min_clearance_mm


def test_cad_step_export_and_3d_fea_conservation(tmp_path: Path):
    cad = build_cad_and_mesh(tmp_path, mesh_size_mm=4.0, mesh_size_interface_mm=2.2)
    exact = analytical_volumes_mm3()

    # Exact BREP volume match against closed-form solid geometry
    assert abs(cad["vol_tungsten_mm3"] - exact["tungsten"]) / exact["tungsten"] < 1e-4
    assert abs(cad["vol_cucrzr_mm3"] - exact["cucrzr"]) / exact["cucrzr"] < 1e-4

    # Valid ISO 10303-21 STEP file exported
    step_text = Path(cad["step_path"]).read_text(encoding="utf-8", errors="ignore")
    assert "ISO-10303-21;" in step_text

    # Drawing PDF & PNG generated
    pdf_p = tmp_path / "drawing.pdf"
    png_p = tmp_path / "drawing.png"
    generate_iso_gps_drawing(pdf_p, png_p, mass_info=cad)
    assert pdf_p.stat().st_size > 5_000
    assert png_p.stat().st_size > 5_000

    # 3D coupled thermal + thermo-elastic FEA physical checks
    fea = run_coupled_thermo_mechanical_fea(
        msh_path=Path(cad["msh_path"]),
        q_flux_mw_m2=5.0,
        h_conv_w_m2k=25_000.0,
        t_bulk_c=30.0,
    )
    # 32 mm x 28 mm * 5 MW/m^2 = 4480 W exact heat input
    assert abs(fea.q_in_watts - 4480.0) / 4480.0 < 1e-3
    assert fea.energy_balance_rel_err < 1e-2
    assert fea.t_max_w_c > fea.t_max_cu_c > fea.t_min_c > 30.0
    assert fea.vm_p99_w_mpa > 50.0
    assert fea.vm_p99_cu_mpa > 30.0
    assert 0.005 < fea.u_max_mm < 0.5
