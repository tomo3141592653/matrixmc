"""Monte Carlo for matrix models."""
from . import exact
from ._linalg import comm, dag, norm2, trace
from .branes import Branes, maximally_diagonalize, radial_density
from .hmc import Samples, load, sample
from .models import (BFSS, BMN, CustomModel, EguchiKawai, GaugedQM, GrossWitten, Hermitian, Model, OneMatrix,
                     PolarizedIKKT, SuperYangMills,
                     SuperQM, Unitary, WordModel, YangMills, fuzzy_spheres, holonomy, spin_matrices, time_correlator)
from .stats import Estimate, estimate, jackknife

__version__ = "0.1.0"
__all__ = ["BFSS", "BMN", "Branes", "CustomModel", "EguchiKawai", "Estimate", "GaugedQM", "GrossWitten", "Hermitian",
           "Model", "OneMatrix", "PolarizedIKKT", "Samples", "SuperQM", "SuperYangMills", "Unitary", "WordModel", "YangMills", "comm", "dag", "estimate", "exact", "fuzzy_spheres", "holonomy",
           "jackknife", "load", "maximally_diagonalize", "norm2", "radial_density", "sample", "spin_matrices", "time_correlator",
           "trace"]
