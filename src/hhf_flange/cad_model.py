"""Parametric 3D OpenCASCADE CAD model and conformal tetrahedral mesh for a
water-cooled tungsten-copper (W-CuCrZr) high-heat-flux test flange.

Original reference design (zero employer/unpublished laboratory data).
All geometric dimensions are in millimeters in the CAD model and converted to
meters for finite-element simulation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import gmsh
import numpy as np


@dataclass(frozen=True)
class FlangeDimensions:
    """Nominal design dimensions in millimeters (ISO-GPS reference model)."""

    base_lx: float = 60.0       # mm (X, along cooling channel)
    base_ly: float = 40.0       # mm (Y)
    base_lz: float = 16.0       # mm (Z, Datum A at z = 0)
    tile_lx: float = 32.0       # mm (W armor tile centered in X)
    tile_ly: float = 28.0       # mm (W armor tile centered in Y)
    tile_lz: float = 6.0        # mm (z = 16..22 mm)
    channel_dia: float = 10.0   # mm (through-bore along X at y=0, z=8)
    channel_z: float = 8.0      # mm
    bolt_dx: float = 44.0       # mm (4x M6 pattern at x = +/- 22 mm)
    bolt_dy: float = 26.0       # mm (4x M6 pattern at y = +/- 13 mm)
    bolt_clear_dia: float = 6.6 # mm (ISO 273 medium clearance for M6)
    cbore_dia: float = 11.0     # mm (M6 SHCS counterbore)
    cbore_depth: float = 6.0    # mm (from top of Cu flange z = 16 down to 10)
    tc_dia: float = 2.0         # mm (2x horizontal thermocouple wells from +Y face)
    tc_depth: float = 12.0      # mm (from y = +20 inward to y = +8)
    tc_z_top: float = 13.5      # mm (2.5 mm below W-Cu interface)
    tc_z_bot: float = 4.5       # mm


# Physical group IDs used consistently by CAD export, meshing, and FEniCSx solver
VOL_CUCRZR = 1
VOL_TUNGSTEN = 2
SURF_HEAT_TOP = 10
SURF_CHANNEL = 20
SURF_MOUNT_BASE = 30
SURF_INTERFACE = 40


def analytical_volumes_mm3(d: FlangeDimensions = FlangeDimensions()) -> Dict[str, float]:
    """Exact closed-form volumes (mm^3) for geometric verification of the OpenCASCADE BREP."""
    v_w = d.tile_lx * d.tile_ly * d.tile_lz
    v_box = d.base_lx * d.base_ly * d.base_lz
    v_chan = np.pi * (0.5 * d.channel_dia) ** 2 * d.base_lx
    # Each bolt hole: full-height clearance bore + counterbore annulus of depth cbore_depth
    v_bolt_one = (
        np.pi * (0.5 * d.bolt_clear_dia) ** 2 * (d.base_lz - d.cbore_depth)
        + np.pi * (0.5 * d.cbore_dia) ** 2 * d.cbore_depth
    )
    v_tc_two = 2.0 * np.pi * (0.5 * d.tc_dia) ** 2 * d.tc_depth
    v_cu = v_box - v_chan - 4.0 * v_bolt_one - v_tc_two
    return {"tungsten": float(v_w), "cucrzr": float(v_cu), "total": float(v_w + v_cu)}


def build_cad_and_mesh(
    out_dir: Path,
    dims: FlangeDimensions = FlangeDimensions(),
    mesh_size_mm: float = 3.0,
    mesh_size_interface_mm: float = 1.6,
) -> Dict[str, float]:
    """Construct the 3D OpenCASCADE assembly, export STEP/STL/MSH, and return volume/mass stats."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    step_path = out_dir / "hhf_cooled_flange.step"
    stl_path = out_dir / "hhf_cooled_flange.stl"
    msh_path = out_dir / "hhf_cooled_flange.msh"

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("hhf_cooled_flange")
        occ = gmsh.model.occ

        # 1. CuCrZr baseplate block centered in X, Y; z in [0, base_lz]
        cu_box = occ.addBox(
            -0.5 * dims.base_lx,
            -0.5 * dims.base_ly,
            0.0,
            dims.base_lx,
            dims.base_ly,
            dims.base_lz,
        )

        # 2. Subtractive features in CuCrZr baseplate
        tools = []
        # Through cooling channel along X
        chan = occ.addCylinder(
            -0.5 * dims.base_lx - 1.0,
            0.0,
            dims.channel_z,
            dims.base_lx + 2.0,
            0.0,
            0.0,
            0.5 * dims.channel_dia,
        )
        tools.append((3, chan))

        # 4x M6 clearance holes + counterbores
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                bx = sx * 0.5 * dims.bolt_dx
                by = sy * 0.5 * dims.bolt_dy
                hole = occ.addCylinder(bx, by, -1.0, 0.0, 0.0, dims.base_lz + 2.0, 0.5 * dims.bolt_clear_dia)
                cbore = occ.addCylinder(
                    bx,
                    by,
                    dims.base_lz - dims.cbore_depth,
                    0.0,
                    0.0,
                    dims.cbore_depth + 1.0,
                    0.5 * dims.cbore_dia,
                )
                tools.extend([(3, hole), (3, cbore)])

        # 2x horizontal thermocouple wells entering from y = +base_ly/2 inward along -Y
        for tz in (dims.tc_z_top, dims.tc_z_bot):
            tc = occ.addCylinder(
                0.0,
                0.5 * dims.base_ly + 1.0,
                tz,
                0.0,
                -(dims.tc_depth + 1.0),
                0.0,
                0.5 * dims.tc_dia,
            )
            tools.append((3, tc))

        cu_cut, _ = occ.cut([(3, cu_box)], tools, removeObject=True, removeTool=True)

        # 3. Tungsten armor tile centered on top (z in [base_lz, base_lz + tile_lz])
        w_tile = occ.addBox(
            -0.5 * dims.tile_lx,
            -0.5 * dims.tile_ly,
            dims.base_lz,
            dims.tile_lx,
            dims.tile_ly,
            dims.tile_lz,
        )

        # 4. Conformal boolean fragment so the W-Cu interface shares exact nodes
        frag_out, _ = occ.fragment(cu_cut, [(3, w_tile)])
        occ.synchronize()

        # Identify volumes by Z-center of mass
        cu_vols, w_vols = [], []
        for dim_t, tag in frag_out:
            if dim_t != 3:
                continue
            _, _, cz = occ.getCenterOfMass(3, tag)
            if cz > dims.base_lz:
                w_vols.append(tag)
            else:
                cu_vols.append(tag)

        assert len(cu_vols) == 1 and len(w_vols) == 1, f"Expected 2 conformal volumes, got Cu={cu_vols}, W={w_vols}"
        vol_cu = occ.getMass(3, cu_vols[0])
        vol_w = occ.getMass(3, w_vols[0])

        # Export ISO 10303 STEP directly from the OpenCASCADE BREP
        gmsh.write(str(step_path))

        # Tag physical volumes
        gmsh.model.addPhysicalGroup(3, cu_vols, VOL_CUCRZR, name="CuCrZr_Flange")
        gmsh.model.addPhysicalGroup(3, w_vols, VOL_TUNGSTEN, name="W_Armor")

        # Identify key boundary surfaces by bounding box / center of mass
        heat_top, channel_surfs, mount_base, iface_surfs = [], [], [], []
        for _, stag in gmsh.model.getEntities(2):
            xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.getBoundingBox(2, stag)
            tol = 1e-3
            if abs(zmin - (dims.base_lz + dims.tile_lz)) < tol and abs(zmax - (dims.base_lz + dims.tile_lz)) < tol:
                heat_top.append(stag)
            elif abs(zmin) < tol and abs(zmax) < tol:
                mount_base.append(stag)
            elif abs(zmin - dims.base_lz) < tol and abs(zmax - dims.base_lz) < tol:
                if abs(xmax - xmin - dims.tile_lx) < 0.5 and abs(ymax - ymin - dims.tile_ly) < 0.5:
                    iface_surfs.append(stag)
            elif (
                abs(xmin - (-0.5 * dims.base_lx)) < 0.5
                and abs(xmax - (0.5 * dims.base_lx)) < 0.5
                and abs(zmin - (dims.channel_z - 0.5 * dims.channel_dia)) < 0.5
                and abs(zmax - (dims.channel_z + 0.5 * dims.channel_dia)) < 0.5
            ):
                channel_surfs.append(stag)

        assert heat_top, "Top heated surface not found"
        assert channel_surfs, "Cooling channel surface not found"
        assert mount_base, "Bottom mounting surface not found"

        gmsh.model.addPhysicalGroup(2, heat_top, SURF_HEAT_TOP, name="HeatFlux_Top")
        gmsh.model.addPhysicalGroup(2, channel_surfs, SURF_CHANNEL, name="CoolingChannel_Wall")
        gmsh.model.addPhysicalGroup(2, mount_base, SURF_MOUNT_BASE, name="Mount_Base")
        if iface_surfs:
            gmsh.model.addPhysicalGroup(2, iface_surfs, SURF_INTERFACE, name="W_Cu_Interface")

        # Mesh sizing: curvature-adaptive meshing for bores/TC wells + interface refinement
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 16)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", mesh_size_mm)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMin", min(0.5, mesh_size_interface_mm * 0.4))
        if iface_surfs:
            f_dist = gmsh.model.mesh.field.add("Distance")
            gmsh.model.mesh.field.setNumbers(f_dist, "SurfacesList", iface_surfs + channel_surfs)
            f_th = gmsh.model.mesh.field.add("Threshold")
            gmsh.model.mesh.field.setNumber(f_th, "InField", f_dist)
            gmsh.model.mesh.field.setNumber(f_th, "SizeMin", mesh_size_interface_mm)
            gmsh.model.mesh.field.setNumber(f_th, "SizeMax", mesh_size_mm)
            gmsh.model.mesh.field.setNumber(f_th, "DistMin", 1.0)
            gmsh.model.mesh.field.setNumber(f_th, "DistMax", 8.0)
            gmsh.model.mesh.field.setAsBackgroundMesh(f_th)

        gmsh.model.mesh.generate(3)
        gmsh.write(str(stl_path))
        gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
        gmsh.write(str(msh_path))

        _, node_coords, _ = gmsh.model.mesh.getNodes()
        n_nodes = len(node_coords) // 3
        elem_types, elem_tags, _ = gmsh.model.mesh.getElements(3)
        n_tets = sum(len(t) for t in elem_tags)

        # Standard room-temperature densities: W = 19.25 g/cm^3, CuCrZr = 8.90 g/cm^3
        mass_w_g = vol_w * 1e-3 * 19.25
        mass_cu_g = vol_cu * 1e-3 * 8.90

        return {
            "vol_tungsten_mm3": float(vol_w),
            "vol_cucrzr_mm3": float(vol_cu),
            "vol_total_mm3": float(vol_w + vol_cu),
            "mass_tungsten_g": float(mass_w_g),
            "mass_cucrzr_g": float(mass_cu_g),
            "mass_total_g": float(mass_w_g + mass_cu_g),
            "n_nodes": int(n_nodes),
            "n_tets": int(n_tets),
            "step_path": str(step_path),
            "stl_path": str(stl_path),
            "msh_path": str(msh_path),
        }
    finally:
        gmsh.finalize()
