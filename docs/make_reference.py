"""Write docs/reference.md from the docstrings: python docs/make_reference.py"""
import inspect
import pathlib
import re

import matrixmc as mm


def text(obj):
    d = inspect.getdoc(obj) or ""
    return re.sub(r":(?:class|func|meth):`~?(?:[\w.]*\.)?(\w+)`", r"`\1`", d).replace("``", "`")


def entry(name, obj):
    sig = str(inspect.signature(obj)).replace("matrixmc.models.", "").replace("'", "")
    sig = re.sub(r" -> .*$", "", re.sub(r": [\w.]+(?= ?[=,)])", "", sig))
    return f"### `{name}{sig}`\n\n```text\n{text(obj)}\n```\n"


groups = {
    "Running": ["sample", "Samples", "load"],
    "Models": [n for n in mm.__all__ if inspect.isclass(getattr(mm, n)) and issubclass(getattr(mm, n), mm.Model)] + ["BFSS", "BMN"],
    "Complex actions": ["langevin", "LangevinSamples", "ComplexModel", "ComplexYangMills", "LorentzianYangMills", "ComplexPolarizedIKKT", "ComplexGrossWitten"],
    "Hamiltonian and bootstrap": ["lowest_states", "States", "quartic_bounds", "word_bounds"],
    "Fields": ["Hermitian", "Unitary"],
    "Analysis": ["Estimate", "estimate", "jackknife", "Branes", "maximally_diagonalize", "radial_density", "time_correlator", "holonomy"],
    "Tools": ["split_sites", "fuzzy_spheres", "spin_matrices"],
}
out = ["# Reference\n\nGenerated from the docstrings by `docs/make_reference.py`.\n"]
for title, names in groups.items():
    out.append(f"## {title}\n")
    out += [entry(n, getattr(mm, n)) for n in names]
out.append("## Exact results, `matrixmc.exact`\n")
out += [entry("exact." + n, f) for n, f in vars(mm.exact).items()
        if inspect.isfunction(f) and f.__module__ == "matrixmc.exact" and not n.startswith("_")]
pathlib.Path(__file__).with_name("reference.md").write_text("\n".join(out))
