"""Optional OpenModelica elaboration route. No OMC backend or solver code used."""

import re
import math
import subprocess
import tempfile
from pathlib import Path

import rumoca

from .frontend import Unsupported
from .guards import prove_initial_aliases
from .tables import expand_tables, time_tables
from .resources import expand_files

CLASS = r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*"
REF = r"[A-Za-z_$][\w$]*(?:\[[0-9, ]+\])?(?:\.[A-Za-z_$][\w$]*(?:\[[0-9, ]+\])?)*"
TOKEN = re.compile(r'"(?:[^"\\]|\\.)*"|(?<!\w)' + REF)
FLAGS = "-d=evaluateAllParameters --replaceEvaluatedParameters=true --scalarizeBindings=true"


PURE = re.compile(r"^function (" + CLASS + r")\b[^\n]*\n.*?^end \1;", re.M | re.S)
BASE_MATH = {
    "sin",
    "cos",
    "tan",
    "asin",
    "acos",
    "atan",
    "atan2",
    "exp",
    "log",
    "log10",
    "sinh",
    "cosh",
    "tanh",
}


def intrinsic(t):
    return t[14:] if t.startswith("Modelica.Math.") and t[14:] in BASE_MATH else t


def include_functions(prefix, body):
    """Keep only transitive pure Modelica definitions needed by the equations."""
    definitions = {}
    for m in PURE.finditer(prefix):
        if re.search(r"^\s*external\b", m[0], re.M):
            continue
        definitions[m[1]] = m[0]
    renamed = {}
    pending = []

    def rewrite(m):
        t = intrinsic(m[0])
        if t not in definitions:
            return t
        if t not in renamed:
            renamed[t] = "ffImported" + str(len(renamed))
            pending.append(t)
        return renamed[t]

    body = TOKEN.sub(rewrite, body)
    chunks = []
    while pending:
        name = pending.pop()
        chunks.append(TOKEN.sub(rewrite, definitions[name]))
    return "\n".join([*chunks, body])


def aggregates(symbols):
    """Reconstruct complete scalarized trailing axes for whole-array references."""
    grouped = {}
    for name, expr in symbols.items():
        match = re.fullmatch(r"(.+)\[([0-9, ]+)\]", name)
        if not match:
            continue
        key = match[1]
        indices = tuple(map(int, match[2].split(",")))
        grouped.setdefault(key, {})[indices] = expr
    result = {}
    for name, group in grouped.items():
        if name in symbols or len(set(map(len, group))) != 1:
            continue
        axes = tuple(map(max, zip(*group)))
        if (
            len(axes) > 16
            or any(min(pos) < 1 for pos in group)
            or math.prod(axes) != len(group)
        ):
            continue

        def emit(prefix):
            if len(prefix) == len(axes):
                return group[prefix]
            return (
                "{"
                + ",".join(emit(prefix + (i,)) for i in range(1, axes[len(prefix)] + 1))
                + "}"
            )

        result[name] = emit(())
    return result


def from_flat(text, msl=None):
    """Adapt scalar names of instantiateModel output to a portable .mo model.
    Evaluated static declarations are omitted. Any remaining reference to one
    fails name resolution instead of inventing a value.
    """
    text = re.sub(r'"(?:[^"\\]|\\.)*"', lambda m: m.group().replace("\n", " "), text)
    m = re.search(r"^class [^\n]+\n", text, re.M)
    if not m:
        raise Unsupported("no flat class returned by OMC")
    lines = text[m.end() :].splitlines()
    prove_initial_aliases(lines)
    schedule = []
    if "ExternalCombi" in text:
        lines = expand_files(lines, msl)
    if "ExternalCombiTimeTable" in text:
        lines, schedule = time_tables(lines)
    if "ExternalCombiTable" in text:
        lines = expand_tables(lines)
    keep = []
    names = {}
    folded = {}
    body = False
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if line in ("equation", "initial equation", "algorithm", "initial algorithm"):
            body = True
        if body:
            if re.fullmatch("end " + CLASS + ";", line) and line == lines[-1].strip():
                break
            keep.append(line)
            continue
        if (
            re.match(r"(?:(?:protected|final|public) )*(?:parameter|constant) ", line)
            and "fixed = false" not in line
        ):
            val = re.match(
                r"^(?:(?:protected|final|public) )*(?:parameter|constant) (?:Real|Integer|Boolean) ("
                + REF
                + r')(?:\(.*\))? = ([-+0-9eE.]+|true|false)(?: "[^"]*")?;$',
                line,
            )
            if val:
                folded[val[1]] = "(" + val[2] + ")"
            continue
        decl = re.match(
            r"((?:(?:protected|public|final|constant|parameter|input|output|discrete) )*)(\w+) ("
            + REF
            + ")(.*)",
            line,
        )
        if not decl:
            raise Unsupported("flat declaration " + line[:70])
        prefix, ty, name, suffix = decl.groups()
        if "constant" in prefix or (
            "parameter" in prefix and "fixed = false" not in suffix
        ):
            continue
        if ty not in ("Real", "Boolean", "Integer") or (
            "discrete" in prefix and "Real" != ty
        ):
            raise Unsupported("flat non-Real variable " + name)
        if name in names:
            raise ValueError("duplicate flattened variable")
        names[name] = "flat" + str(len(names))
        prefix = (
            prefix.replace("protected ", "")
            .replace("public ", "")
            .replace("final ", "")
        )
        keep.append(prefix + ty + " " + name + suffix)

    arrays = aggregates({**folded, **names})

    def token(m):
        t = intrinsic(m.group())
        return names.get(t, folded.get(t, arrays.get(t, t)))

    body = TOKEN.sub(token, "\n".join(keep))
    src = (
        "model ScalarModel\n"
        + include_functions(text[: m.start()], body)
        + "\nend ScalarModel;"
    )
    ir = rumoca.Session().loads(src, model="ScalarModel").to_dict("dae")
    if ir["schema_version"] != 59:
        raise Unsupported("DAE schema mismatch")
    inv = {v: k for k, v in names.items()}
    data = ir["storage"]
    for var in data["variables"]:
        var["name"] = inv[var["name"]]
    if schedule:
        data["ff_table_knots"] = schedule
    return data


def quote(path):
    return '"' + Path(path).resolve().as_posix().replace('"', '\\"') + '"'


def commands(msl, libs):
    files = []
    if msl:
        files.extend(
            Path(msl) / p
            for p in [
                "Complex.mo",
                "ModelicaServices/package.mo",
                "Modelica/package.mo",
            ]
        )
    for path in libs:
        p = Path(path)
        if p.is_dir():
            p = p / "package.mo"
        if p not in files:
            files.append(p)
    return ['setCommandLineOptions("' + FLAGS + '");'] + [
        "loadFile(" + quote(f) + ");" for f in files
    ]


def flatten(names, msl, libs, exe, folder):
    lines = commands(msl, libs)
    for name in names:
        if not re.fullmatch(CLASS, name):
            raise ValueError("invalid model name")
        lines += [
            "writeFile("
            + quote(folder / (name + ".flat"))
            + ",instantiateModel("
            + name
            + "));",
            "getErrorString();",
        ]
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "flat.mos"
        path.write_text("\n".join(lines))
        r = subprocess.run(
            [exe, "flat.mos"], cwd=temp, capture_output=True, text=True, timeout=180
        )
        if r.returncode:
            raise RuntimeError("OMC failed " + r.stderr[-750:])
        return r.stdout


def scalar_listing(name, msl, libs, exe):
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        log = flatten([name], msl, libs, exe, folder)
        path = folder / (name + ".flat")
        if not path.exists() or not path.stat().st_size:
            raise ValueError(log[-900:])
        return path.read_text()


def load_omc(name, msl, libs, exe):
    return from_flat(scalar_listing(name, msl, libs, exe), msl)
