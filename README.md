# Water-Cooled W–CuCrZr High-Heat-Flux Test Flange: 3D CAD, ISO-GPS GD&T & 3D FEniCSx FEA

An original, end-to-end mechanical and thermo-structural design package demonstrating **parametric 3D BREP CAD (OpenCASCADE / STEP AP214)**, **ISO-GPS / GD&T technical drawing & tolerance stackup**, and **3D coupled thermal + thermo-elastic finite-element analysis (FEniCSx / `dolfinx`)** on a single conformal geometry.

> **Originality & Scope Disclosure:** This is an original reference design built from scratch using standard literature material properties (`W`, `CuCrZr`) and textbook boundary conditions. Nothing in this repository uses unpublished employer or laboratory data.

---

## 1. Engineering Deliverables Included

| Deliverable | File | Verification |
|---|---|---|
| **3D BREP CAD Model (ISO 10303-21 STEP)** | [`outputs/hhf_cooled_flange.step`](outputs/hhf_cooled_flange.step) | Total BREP volume `35,338.94 mm³` matches closed-form analytical geometry to **0.0000%** (`370.2 g`: `103.5 g W` + `266.7 g CuCrZr`) |
| **3D Conformal Surface & Volume Mesh** | [`outputs/hhf_cooled_flange.stl`](outputs/hhf_cooled_flange.stl) / `.msh` | `10,099` nodes, `45,865` tetrahedra with shared conformal nodes across the brazed W–Cu interface |
| **ISO-GPS / GD&T Engineering Drawing (A3 PDF)** | [`outputs/HHF_Flange_ISO_GPS_Drawing.pdf`](outputs/HHF_Flange_ISO_GPS_Drawing.pdf) | First-angle ISO-E Top, Front, Section A–A, Datums A/B/C, Flatness `0.02`, Parallelism `0.03 | A`, True Position `Ø0.10 (M) | A | B | C`, M6 fixed-fastener stackup (`WC = +0.150 mm`, `RSS = +0.179 mm`, PASS) |
| **3D Coupled Thermo-Mechanical FEA (FEniCSx)** | [`src/hhf_flange/fea_solver.py`](src/hhf_flange/fea_solver.py) | `5 MW/m²` surface flux, `h = 25 kW/m²K` water cooling at `30 °C`; energy balance `Q_in = Q_out = 4,480.0 W` (**rel. error `1.99e-11`**); `T_max(W) = 467.4 °C`, `T_max(CuCrZr) = 260.1 °C`, P99 CTE-mismatch von Mises `750 MPa (W)` / `339 MPa (CuCrZr)` |

---

## 2. Visual Summary

### ISO-GPS / GD&T Engineering Drawing (A3 Landscape)
![ISO-GPS GD&T Drawing](figures/gdt_drawing_preview.png)

### 3D FEniCSx Midplane (`x = 0`) Steady-State Temperature & CTE-Mismatch von Mises Stress
![3D FEA Contours](figures/fea_thermal_stress.png)

*Note: The elastic solution intentionally reports P99 stress rather than corner-singularity maxima at the sharp bimaterial W–Cu edge; real cyclic lifetime assessment would add temperature-dependent elasto-plasticity for CuCrZr.*

---

## 3. Reproduce & Verify

Requires Python ≥ 3.10 with `gmsh`, `dolfinx` (FEniCSx), `numpy`, `matplotlib`, and `pytest`:

```bash
pytest -v
python scripts/build_all.py
```
