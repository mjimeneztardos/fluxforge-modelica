"""Pure vector calls with a dense first-order Jacobian and standalone C sources.

The host library exists only to let CasADi evaluate and differentiate the
same call during reduction. The FMU links the sources again from scratch.
"""

from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import casadi as ca
from .errors import Unsupported
from . import layout
from .functions import Record


@dataclass
class Kernel:
    name: str
    call: ca.Function
    sources: dict
    metadata: dict
    shapes: list


def shape(g, decl, depth=0):
    t = g.data["value_types"][decl["value_type"]]
    if t["record_fields"]:
        if depth > 12 or t["dimensions"]:
            raise Unsupported("native record array or excessive record depth")
        return Record(
            decl["value_type"],
            tuple(shape(g, f, depth + 1) for f in t["record_fields"]),
        )
    if t["scalar"] not in ("integer", "boolean", "real"):
        raise Unsupported("procedure needs numeric values of known shape")
    return layout.checked(t["dimensions"])


def width(form):
    if isinstance(form, Record):
        return sum(map(width, form.members))
    return math.prod(form)


def flatten(value, form):
    from .frontend import dimensions, scalars

    if isinstance(form, Record):
        if not isinstance(value, Record) or form.type_id != value.type_id:
            raise Unsupported("native record type mismatch")
        return [
            v
            for x, field in zip(value.members, form.members, strict=True)
            for v in flatten(x, field)
        ]
    if not isinstance(value, ca.SX) or dimensions(value) != form:
        raise Unsupported("native procedure shape mismatch")
    return scalars(value)


def unpack(form, values):
    from .frontend import cat_dims

    if isinstance(form, Record):
        return Record(form.type_id, tuple(unpack(f, values) for f in form.members))
    return cat_dims(form, [next(values) for _ in range(width(form))])


def abi(name, n, m):
    # CasADi's compact dense sparsity format. Jacobian columns are input seeds.
    return f"""
typedef long long ff_index;
#define FF_ARGS const double **arg, double **res, ff_index *iw, double *w, int mem
static const ff_index xin[] = {{{n},1,1}}, yout[] = {{{m},1,1}}, jac[] = {{{m},{n},1}};
ff_index {name}_n_in(void) {{ return 1; }}
ff_index {name}_n_out(void) {{ return 1; }}
const ff_index *{name}_sparsity_in(ff_index k) {{return xin;}}
const ff_index *{name}_sparsity_out(ff_index k) {{return yout;}}
ff_index jac_{name}_n_in(void) {{ return 2; }}
ff_index jac_{name}_n_out(void) {{ return 1; }}
const ff_index *jac_{name}_sparsity_in(ff_index k) {{return k ? yout : xin;}}
const ff_index *jac_{name}_sparsity_out(ff_index k) {{return jac;}}
int {name}(FF_ARGS) {{
    double zero[{n}]={{0}};
    if (res[0] && !ff_eval(arg[0] ? arg[0] : zero,-1,res[0]))
        for(int i=0;i<{m};i++) res[0][i]=NAN;
    return 0;
}}
int jac_{name}(FF_ARGS) {{
    double zero[{n}]={{0}};
    if (res[0]) for(int j=0;j<{n};j++)
        if (!ff_eval(arg[0] ? arg[0] : zero,j,res[0]+j*{m}))
            for(int i=0;i<{m};i++) res[0][j*{m}+i]=NAN;
    return 0;
}}
"""


def compile_call(graph, k, args):
    from .frontend import vec

    fn = graph.data["functions"][k]
    forms = [shape(graph, p) for p in fn["parameters"]]
    outputs = [shape(graph, p) for p in fn["outputs"]]
    values = vec(
        [v for a, form in zip(args, forms, strict=True) for v in flatten(a, form)]
    )
    n, m = values.numel(), sum(map(width, outputs))
    if not (0 < n <= 512 and 0 < m <= 512):
        raise Unsupported("native procedure input/output size")
    if k not in graph.native_calls:
        root = tempfile.TemporaryDirectory(prefix="ffcall-")
        try:
            folder = Path(root.name)
            name = "ffproc" + str(k)
            sources, units = {}, []
            if fn.get("external"):
                from .external import emit_external

                code, method, sources, units = emit_external(graph, k)
            else:
                from .procedures import Procedure

                code = Procedure(graph, k, name).generate(folder)
                method = "forward AD through executed control flow"
            filename = name + ".c"
            sources[filename] = (
                "#include <math.h>\n" + code + abi(name, n, m)
            ).encode()
            dependencies = []
            if not fn.get("external"):
                # Nested compiled calls occur in the expression kernels.
                for child in graph.native_calls.values():
                    if ("int " + child.name + "(") in code:
                        dependencies.append(child)
            for child in dependencies:
                sources.update(child.sources)
                units.extend([child.metadata["unit"], *child.metadata["link"]])
            units = sorted(dict.fromkeys(units), key=lambda u: u.endswith(".a"))
            for rel, source in sources.items():
                (folder / rel).write_bytes(source)
            if sys.platform not in ("linux", "darwin"):
                raise Unsupported("native function compilation requires a Unix host")
            lib = folder / (name + (".so" if sys.platform == "linux" else ".dylib"))
            cmd = [
                os.getenv("CC") or "cc",
                "-std=c99",
                "-O2",
                "-fPIC",
                "-dynamiclib" if sys.platform == "darwin" else "-shared",
                "-Werror=implicit-function-declaration",
                filename,
                *units,
                "-lm",
                "-o",
                lib.name,
            ]
            p = subprocess.run(
                cmd, cwd=folder, timeout=60, capture_output=True, text=True
            )
            if p.returncode:
                raise Unsupported("native function C compilation: " + p.stderr[:650])
            f = ca.external(name, str(lib))
            info = dict(
                name=fn["name"],
                unit=filename,
                link=units,
                derivative=method,
                source_sha256={
                    rel: hashlib.sha256(b).hexdigest() for rel, b in sources.items()
                },
            )
            graph.native_calls[k] = Kernel(name, f, sources, info, outputs)
        finally:
            # Unix keeps the loaded mapping alive after unlink. Serialized
            # CasADi functions with these ephemeral paths are never exported.
            root.cleanup()
    unit = graph.native_calls[k]
    y = iter(ca.vertsplit(unit.call(values)))
    return tuple(unpack(form, y) for form in unit.shapes)


def stage_sources(p, src):
    files = {}
    for fn in p.native_calls:
        for rel, data in fn.sources.items():
            if rel in files and files[rel] != data:
                raise Unsupported("conflicting external source " + rel)
            if rel not in files and (src / rel).exists():
                raise Unsupported("reserved external source " + rel)
            files[rel] = data
    for rel, data in files.items():
        (src / rel).write_bytes(data)
    return link_units(p)


def link_units(p):
    extras = list(
        dict.fromkeys(u for fn in p.native_calls for u in fn.metadata["link"])
    )
    return list(
        dict.fromkeys(
            [fn.metadata["unit"] for fn in p.native_calls]
            + sorted(extras, key=lambda f: f.endswith(".a"))
        )
    )
