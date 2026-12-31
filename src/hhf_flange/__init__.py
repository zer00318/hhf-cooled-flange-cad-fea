"""Water-cooled W-CuCrZr high-heat-flux test flange: OpenCASCADE CAD, ISO-GPS GD&T, and 3D FEniCSx FEA."""

from .cad_model import FlangeDimensions, analytical_volumes_mm3, build_cad_and_mesh
from .fea_solver import FEAResult, run_coupled_thermo_mechanical_fea
from .gdt_drawing import StackupResult, generate_iso_gps_drawing, m6_fastener_tolerance_stackup

__all__ = [
    "FEAResult",
    "FlangeDimensions",
    "StackupResult",
    "analytical_volumes_mm3",
    "build_cad_and_mesh",
    "generate_iso_gps_drawing",
    "m6_fastener_tolerance_stackup",
    "run_coupled_thermo_mechanical_fea",
]
