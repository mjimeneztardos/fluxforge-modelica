"""Opt-in, stateless Modelica external C ABI for scalar and vector Real data.

The supplied directory is a trust grant: compiled C is executed during model
translation. A directory restriction is not an execution sandbox.
"""

import math
from pathlib import Path
import re

from .errors import Unsupported
from .native_calls import shape

NAME = r"[A-Za-z_][A-Za-z_0-9]*"
LOCAL = r"([a-zA-Z_][\w.-]*\.(?:c|h))"
INCLUDE = r'\s*#\s*include\s*"' + LOCAL + r'"\s*'


def emit_external(graph, k):
    functions = graph.data["functions"]
    root = Path(graph.data["ff_external_dir"]).resolve(strict=True)
    sources, headers, units = {}, [], []

    def capture(filename):
        if filename in sources:
            return
        if not re.fullmatch(
            r"[A-Za-z_][\w.-]*\.(c|h|a)", filename
        ) or filename.startswith(("ffproc", "runtime.", "equations.", "config.")):
            raise Unsupported("invalid or reserved external filename")
        path = (root / filename).resolve()
        if path.parent != root or not path.is_file():
            raise Unsupported("missing or escaped external file " + filename)
        sources[filename] = path.read_bytes()
        if filename.endswith(".a"):
            if not sources[filename].startswith(b"!<arch>\n"):
                raise Unsupported("expected a self-contained static archive")
            return
        for line in sources[filename].decode().splitlines():
            if re.match(r'\s*#\s*include\s*"', line):
                match = re.fullmatch(INCLUDE, line)
                if not match:
                    raise Unsupported(
                        "only sibling external source includes are supported"
                    )
                capture(match.group(1))

    def bind(i, expected_in=None, expected_out=None):
        fn = functions[i]
        ext = fn.get("external") or {}
        if ext.get("language") != "c" or ext.get("purity") != "pure":
            raise Unsupported("external C requires an explicitly pure function")
        symbol = ext["symbol"]
        if not re.fullmatch(NAME, symbol):
            raise Unsupported("invalid C symbol")

        def shapes(decls):
            result = []
            for p in decls:
                dims = shape(graph, p)
                if (
                    graph.data["value_types"][p["value_type"]]["scalar"] != "real"
                    or len(dims) > 1
                    or not math.prod(dims)
                ):
                    raise Unsupported(
                        "external C requires scalar or vector Real declarations"
                    )
                result.append(dims)
            return result

        ins, outs = shapes(fn["parameters"]), shapes(fn["outputs"])
        if expected_in is not None and (ins != expected_in or outs != expected_out):
            raise Unsupported("external derivative signature mismatch")
        link = ext["linkage"]
        if link.get("include_directory") or link.get("library_directory"):
            raise Unsupported("use a flat trusted external directory")
        match = re.fullmatch(INCLUDE, link.get("include") or "")
        if not match:
            raise Unsupported("use Include with a quoted sibling .c or .h file")
        file = match.group(1)
        capture(file)
        if file not in headers:
            headers.append(file)
        for lib in link["libraries"]:
            if not re.fullmatch(NAME, lib):
                raise Unsupported("expected a local library name")
            source = lib + ".c"
            unit = source if (root / source).is_file() else "lib" + lib + ".a"
            capture(unit)
            if unit not in units and unit != file:
                units.append(unit)

        def offsets(shapes):
            pos = 0
            for dims in shapes:
                yield pos
                pos += math.prod(dims)

        input_pos = list(offsets(ins))
        output_pos = list(offsets(outs))
        writes = set()
        args = []
        for a in ext["arguments"]:
            if "input" in a:
                item = graph.nodes[a["input"]]
                fp = item.get("coordinate", {})
                if isinstance(fp, dict) and "function_parameter" in fp:
                    fp = fp["function_parameter"]
                    idx = fp["ordinal"]
                    if fp["function"] != i:
                        raise Unsupported("external input owner")
                    j = input_pos[idx]
                    args.append(f"(a+{j})" if ins[idx] else f"a[{j}]")
                elif "integer" in item.get("literal", {}):
                    value = item["literal"]["integer"]
                    if type(value) != int or not -(2**31) <= value < 2**31:
                        raise Unsupported("external integer range")
                    args.append(str(value))
                else:
                    raise Unsupported(
                        "external C arguments must be inputs or integer extents"
                    )
            elif "output" in a and a["output"] not in writes:
                idx = a["output"]
                args.append(f"(out+{output_pos[idx]})")
                writes.add(idx)
            else:
                raise Unsupported("invalid external argument or duplicate write")
        ret = ext["result"]
        lhs = ""
        if ret is not None:
            if ret in writes or outs[ret]:
                raise Unsupported("external C return must be a distinct scalar")
            writes.add(ret)
            lhs = f"out[{output_pos[ret]}]="
        if writes != set(range(len(outs))):
            raise Unsupported("external C has unassigned outputs")
        return ins, outs, lhs + symbol + "(" + ",".join(args) + ");"

    ins, outs, primal = bind(k)
    n, m = sum(map(math.prod, ins)), sum(map(math.prod, outs))
    derivatives = functions[k]["derivatives"]
    if derivatives:
        if (
            len(derivatives) != 1
            or derivatives[0]["inputs"] != ["Differentiate"] * len(ins)
            or derivatives[0].get("previous") is not None
        ):
            raise Unsupported("expected one first-order external derivative")
        _, _, tangent = bind(derivatives[0]["target"], ins + ins, outs)
        method = "Modelica derivative annotation"
        deriv = f"a[{n}+seed]=1.0; {tangent}"
    elif graph.data.get("ff_allow_fd"):
        method = "central finite differences"
        graph.warnings.append("Numerical external derivative: " + functions[k]["name"])
        deriv = f"""
        const double h = 6.055454452393343e-6*fmax(1.0,fabs(x[seed]));
        double upper[{m}];
        a[seed]=x[seed]+h;
        {primal}
        for(int i=0;i<{m};i++) {{upper[i]=out[i];out[i]=NAN;}}
        a[seed]=x[seed]-h;
        {primal}
        for(int i=0;i<{m};i++) out[i]=(upper[i]-out[i])/(2*h);
        """
    else:
        raise Unsupported(
            "provide annotation(derivative=...) or opt in with --allow-fd"
        )
    if any(f in headers for f in units):
        raise Unsupported("external C source included and separately linked")
    includes = "".join(f'#include "{h}"\n' for h in headers)
    code = (
        includes
        + f"""
static int ff_eval(const double *x,int seed,double *out) {{
    double a[{2 * n}]={{0}};
    for(int i=0;i<{n};i++) a[i]=x[i];
    for(int i=0;i<{m};i++) out[i]=NAN;
    if(seed<0) {{ {primal} }} else {{ {deriv} }}
    for(int i=0;i<{m};i++) if(!isfinite(out[i])) return 0;
    return 1;
}}
"""
    )
    return code, method, sources, units
