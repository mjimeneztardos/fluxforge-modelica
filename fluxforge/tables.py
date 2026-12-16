"""Translate literal MSL 1D/2D lookup tables to differentiable piecewise arithmetic."""

import json
import math
import re

import numpy as np
from .frontend import Unsupported
from .guards import NAME, NUMBER

SMOOTH = (
    "LinearSegments",
    "ContinuousDerivative",
    "ConstantSegments",
    "MonotoneContinuousDerivative1",
    "MonotoneContinuousDerivative2",
    "ModifiedContinuousDerivative",
)
EXTRA = ("HoldLastPoint", "LastTwoPoints")


def slopes(x, y, method):
    """Hermite end slopes on a strictly increasing axis."""
    h = np.diff(x)
    m = np.diff(y) / h
    if len(m) == 1:
        return [m[0], m[0]]
    if method in (SMOOTH[1], SMOOTH[5]):
        # Akima weights depend on the two secants to either side of each knot.
        d = np.r_[
            3 * m[0] - 2 * m[1],
            2 * m[0] - m[1],
            m,
            2 * m[-1] - m[-2],
            3 * m[-1] - 2 * m[-2],
        ]
        w = abs(np.diff(d))
        if method == SMOOTH[5]:
            w += 0.5 * abs(d[1:] + d[:-1])
        out = []
        for i in range(len(x)):
            a, b = w[i + 2], w[i]
            if a + b:
                out.append((a * d[i + 1] + b * d[i + 2]) / (a + b))
            else:
                out.append((d[i + 1] + d[i + 2]) / 2 if method == SMOOTH[1] else 0.0)
        return out
    if method not in SMOOTH[3:5]:
        raise Unsupported("unknown Hermite interpolation")
    out = [m[0]]
    for a, b, u, v in zip(m, m[1:], h, h[1:]):
        if a * b <= 0:
            val = 0.0
        elif method == SMOOTH[3]:
            val = 3 * (u + v) / ((u + 2 * v) / a + (2 * u + v) / b)
        else:
            val = math.copysign(
                min(2 * abs(a), 2 * abs(b), abs((a * v + b * u) / (u + v))), a
            )
        out.append(val)
    return out + [m[-1]]


def number(x):
    if not math.isfinite(float(x)):
        raise Unsupported("nonfinite interpolation coefficient")
    return "(" + repr(float(x)) + ")"


def pieces(u, x, parts, closed_end=False):
    """Balanced comparisons avoid a long right-nested expression."""

    def split(lo, hi):
        if lo == hi:
            return parts[lo]
        mid = (lo + hi) // 2
        op = " <= " if closed_end and mid == len(x) - 1 else " < "
        return (
            "(if "
            + u
            + op
            + number(x[mid])
            + " then "
            + split(lo, mid)
            + " else "
            + split(mid + 1, hi)
            + ")"
        )

    return split(0, len(parts) - 1)


def interp(u, axis, values, method, extra, *, closed_end=True):
    x = np.asarray(axis, dtype=float)
    if (
        method not in SMOOTH
        or extra not in EXTRA
        or len(x) != len(values)
        or len(x) == 0
    ):
        raise Unsupported("table method or dimensions")
    if not np.isfinite(x).all() or not (np.diff(x) > 0).all():
        raise Unsupported("non-increasing table")
    val = [v if isinstance(v, str) else number(v) for v in values]
    if len(val) == 1:
        return val[0]
    linear = method == SMOOTH[0] or (len(val) == 2 and method != SMOOTH[2])
    constant = method == SMOOTH[2]
    if not (linear or constant):
        y = np.asarray(values, dtype=float)
        m = slopes(x, y, method)
    parts = []
    for i, dx in enumerate(np.diff(x)):
        t = "(" + u + " - " + number(x[i]) + ")"
        if constant:
            parts.append(val[i])
        elif linear:
            parts.append(
                "("
                + val[i]
                + " + "
                + t
                + " / "
                + number(dx)
                + " * ("
                + val[i + 1]
                + " - "
                + val[i]
                + "))"
            )
        else:
            secant = (y[i + 1] - y[i]) / dx
            c = (3 * secant - 2 * m[i] - m[i + 1]) / dx
            d = (m[i] + m[i + 1] - 2 * secant) / (dx * dx)
            parts.append(
                "("
                + val[i]
                + " + "
                + t
                + " * ("
                + number(m[i])
                + " + "
                + t
                + " * ("
                + number(c)
                + " + "
                + t
                + " * "
                + number(d)
                + ")))"
            )
    if extra == "HoldLastPoint":
        lo, hi = val[0], val[-1]
    elif constant:
        raise Unsupported("constant table linear extrapolation")
    elif linear:
        lo, hi = parts[0], parts[-1]
    else:

        def end(i):
            return (
                "("
                + val[i]
                + " + ("
                + u
                + " - "
                + number(x[i])
                + ") * "
                + number(m[i])
                + ")"
            )

        lo, hi = end(0), end(-1)
    if linear and extra == "LastTwoPoints":
        return pieces(u, x[1:-1], parts)
    return pieces(u, x, [lo] + parts + [hi], closed_end=closed_end and not constant)


def interp2(u, v, arr, method, extra):
    if method == "ContinuousDerivative":
        if extra != "LastTwoPoints":
            raise Unsupported("unverified derivative of held 2D spline")
        from .bicubic import bicubic

        return bicubic(u, v, arr, extra)
    if method not in ("LinearSegments", "ConstantSegments"):
        raise Unsupported("bivariate spline")
    if min(arr.shape) < 2:
        raise Unsupported("invalid 2D table")
    x, y = arr[1:, 0], arr[0, 1:]

    def grid(method, extra):
        rows = [
            interp(v, y, row[1:], method, extra, closed_end=False) for row in arr[1:]
        ]
        return interp(u, x, rows, method, extra, closed_end=False)

    if method == "ConstantSegments":
        if extra != "LastTwoPoints":
            raise Unsupported("unverified derivative of held 2D constant table")
        inside = grid(method, "HoldLastPoint")
        linear = grid("LinearSegments", extra)
        tests = []
        for arg, axis in ((u, x), (v, y)):
            if len(axis) > 1:
                tests.append(
                    "("
                    + arg
                    + " < "
                    + number(axis[0])
                    + " or "
                    + arg
                    + " > "
                    + number(axis[-1])
                    + ")"
                )
        # At the upper boundary, the constant value is selected from inside,
        # while the positive coordinate derivative uses the outside slope.
        # A zero-valued linear term encodes the right derivative at the knot.
        for arg, axis, other, domain, values in (
            (u, x, v, y, arr[1:, 1:]),
            (v, y, u, x, arr[1:, 1:].T),
        ):
            if len(axis) < 2:
                continue
            slope = (values[-1] - values[-2]) / (axis[-1] - axis[-2])
            edge = interp(other, domain, slope, "LinearSegments", "LastTwoPoints")
            end = number(axis[-1])
            inside = (
                "("
                + inside
                + " + (if "
                + arg
                + " >= "
                + end
                + " then ("
                + arg
                + " - "
                + end
                + ") * "
                + edge
                + " else 0.0))"
            )
        if not tests:
            return inside
        return "(if " + " or ".join(tests) + " then " + linear + " else " + inside + ")"
    return grid(method, extra)


DECL = re.compile(
    r"\b("
    + NAME
    + r')\s*=\s*Modelica\.Blocks\.Types\.ExternalCombiTable([12])D\.constructor\("NoName",\s*"NoName",\s*(\{[0-9.,Ee+{}\s-]+?\}),\s*(?:(\{[\d,\s]+\}),\s*)?Modelica\.Blocks\.Types\.Smoothness\.(\w+),\s*Modelica\.Blocks\.Types\.Extrapolation\.(\w+),'
)
CALL = re.compile(
    r"Modelica\.Blocks\.Tables\.Internal\.getTable([12])DValue(?:NoDer2?)?\(("
    + NAME
    + r"),\s*(\d+|"
    + NAME
    + r"),\s*("
    + NAME
    + r")\)"
)


def expand_tables(lines):
    tables = {}
    for l in lines:
        if ".constructor(" not in l:
            continue
        m = DECL.search(l)
        if not m:
            continue
        name, kind, rows, cols, method, extra = m.groups()
        if len(rows) > 50000:
            raise Unsupported("literal table budget")
        data = np.array(
            json.loads(rows.replace("{", "[").replace("}", "]")), dtype=float
        )
        if data.ndim != 2 or not np.isfinite(data).all() or data.size > 1024:
            raise Unsupported("table shape or size")
        columns = [int(i) - 1 for i in re.findall(r"\d+", cols or "")]
        tables[name] = (kind, data, columns, method, extra)

    def replace(m):
        dimension, name, arg, u = m.groups()
        if name not in tables:
            return m[0]
        kind, arr, cols, method, extra = tables[name]
        if dimension != kind:
            raise Unsupported("mixed table dimensions")
        if dimension == "1":
            if not arg.isdigit() or not 1 <= int(arg) <= len(cols):
                raise Unsupported("variable table column")
            col = cols[int(arg) - 1]
            if not 1 <= col < arr.shape[1]:
                raise Unsupported("table column")
            return interp(u, arr[:, 0], arr[:, col], method, extra)
        return interp2(arg, u, arr, method, extra)

    return [CALL.sub(replace, l) if "getTable" in l else l for l in lines]


# Lower a literal time table to the equivalent interpolant and knot schedule.
# Only remove the protected scheduler variables of a recognized standard table.
TIME_DECL = re.compile(
    r"("
    + NAME
    + r')\.tableID\s*=\s*Modelica\.Blocks\.Types\.ExternalCombiTimeTable\.constructor\("NoName",\s*"NoName",\s*(\{[0-9.,Ee+{}\s-]+?\}),\s*('
    + NUMBER
    + r"),\s*\{([\d,\s]+)\},\s*Modelica.Blocks.Types.Smoothness\.(\w+),\s*Modelica.Blocks.Types.Extrapolation\.(\w+),\s*("
    + NUMBER
    + r"),\s*Modelica.Blocks.Types.TimeEvents\.(\w+),"
)
TIME_VALUE = re.compile(
    r"Modelica\.Blocks\.Tables\.Internal\.getTimeTableValue(?:NoDer2?)?\(("
    + NAME
    + r")\.tableID,\s*(\d+),\s*\1\.timeScaled,\s*\1\.nextTimeEventScaled,\s*pre\(\1\.nextTimeEventScaled\)\)"
)


def time_expr(u, x, y, method, extra, start, shift):
    if extra not in (*EXTRA, "Periodic") or method not in SMOOTH:
        raise Unsupported("time-table policy")
    if len(x) == 0 or np.any(np.diff(x) < 0):
        raise Unsupported("nonmonotone time axis")
    z = "(" + u + " - " + number(shift) + ")"
    if len(x) == 1:
        value = number(y[0])
    elif (
        x[-1] == x[0]
        and method == "ConstantSegments"
        and len(x) == 2
        and extra != "Periodic"
    ):
        value = (
            "(if "
            + z
            + " < "
            + number(x[0])
            + " then "
            + number(y[0])
            + " else "
            + number(y[1])
            + ")"
        )
    elif x[-1] == x[0]:
        raise Unsupported("empty time-table span")
    else:
        if extra == "Periodic":
            span = number(x[-1] - x[0])
            z = (
                "("
                + z
                + " - "
                + span
                + "*floor(("
                + z
                + " - "
                + number(x[0])
                + ")/"
                + span
                + "))"
            )
        if method not in ("LinearSegments", "ConstantSegments"):
            value = interp(
                z, x, y, method, extra if extra != "Periodic" else "HoldLastPoint"
            )
        else:
            # At a jump, the first ordinate is the left limit and the last
            # one is the right limit. Zero-length segments never divide.
            vals, lo, counts = np.unique(x, return_index=True, return_counts=True)

            def segment(i, j):
                if x[i] == x[j]:
                    return number(y[i])
                return (
                    "("
                    + number(y[i])
                    + " + ("
                    + z
                    + " - "
                    + number(x[i])
                    + ") * "
                    + number((y[j] - y[i]) / (x[j] - x[i]))
                    + ")"
                )

            parts = [number(y[0]) if extra != "LastTwoPoints" else segment(0, 1)]
            for k in range(len(vals) - 1):
                i = lo[k] + counts[k] - 1
                parts.append(
                    number(y[i]) if method == "ConstantSegments" else segment(i, i + 1)
                )
            parts.append(
                number(y[-1])
                if extra != "LastTwoPoints"
                else segment(len(y) - 1, len(y) - 2)
            )
            value = pieces(
                z,
                vals,
                parts,
                closed_end=method == "LinearSegments"
                and counts[-1] == 1
                and extra != "Periodic",
            )
    return "(if " + u + " < " + number(start) + " then 0.0 else " + value + ")"


def time_tables(lines):
    specs = {}
    schedule = set()
    for l in lines:
        m = TIME_DECL.search(l)
        if not m:
            continue
        name, rows, start, cols, kind, extra, shift, events = m.groups()
        a = np.array(json.loads(rows.replace("{", "[").replace("}", "]")), dtype=float)
        if a.ndim != 2 or not np.isfinite(a).all() or a.size > 2048:
            raise Unsupported("time-table shape")
        cols = [int(i) - 1 for i in cols.split(",")]
        specs[name] = (a, float(start), cols, kind, extra, float(shift), events)
    if not specs:
        return lines, []
    text = "\n".join(lines)
    for name, (a, start, cols, kind, extra, shift, events) in specs.items():
        z = re.escape(name)
        match = re.search(
            r"(?m)^  " + z + r"\.timeScaled = time(?: / (" + NUMBER + r"))?;", text
        )
        if not match:
            raise Unsupported("nonstandard time-table scaling")
        scale = float(match[1] or 1.0)
        if scale <= 0:
            raise Unsupported("invalid time scale")
        schedule.add((start * scale, 0.0))
        if events != "NoTimeEvents":
            period = scale * (a[-1, 0] - a[0, 0]) if extra == "Periodic" else 0.0
            for k in range(len(a)):
                if (
                    events == "AtDiscontinuities"
                    and k not in (0, len(a) - 1)
                    and a[k, 0] != a[k - 1, 0]
                ):
                    continue
                at = scale * (shift + a[k, 0])
                if period > 0:
                    at += math.ceil((start * scale - at) / period) * period
                if at >= start * scale:
                    schedule.add((at, period))
        # Match the standard four-line scheduler. Reject any other side effects.
        pat = (
            r"(?m)^  when \{time >= pre\("
            + z
            + r"\.nextTimeEvent\), initial\(\)\} then\n"
            r"    "
            + z
            + r"\.nextTimeEventScaled = Modelica\.Blocks\.Tables\.Internal\.getNextTimeEvent\("
            + z
            + r"\.tableID, "
            + z
            + r"\.timeScaled\);\n"
            r"    "
            + z
            + r"\.nextTimeEvent = if "
            + z
            + r"\.nextTimeEventScaled < [0-9.eE+-]+ then "
            + z
            + r"\.nextTimeEventScaled(?: \* [0-9.eE+-]+)? else [0-9.eE+-]+;\n  end when;"
        )
        text, count = re.subn(pat, "", text)
        if count != 1:
            raise Unsupported("unrecognized time-table scheduler")
        text, count = re.subn(
            r"(?m)^  protected discrete Real "
            + z
            + r"\.nextTimeEvent(?:Scaled)?\(.*?;$",
            "",
            text,
        )
        if count != 2:
            raise Unsupported("unrecognized time-table storage")

    def value(m):
        name, j = m.groups()
        a, start, cols, method, extra, shift, events = specs[name]
        if not 1 <= int(j) <= len(cols):
            raise Unsupported("time-table column index")
        col = cols[int(j) - 1]
        if not 1 <= col < a.shape[1]:
            raise Unsupported("invalid time-table column")
        return time_expr(
            name + ".timeScaled", a[:, 0], a[:, col], method, extra, start, shift
        )

    text = TIME_VALUE.sub(value, text)
    if any(n + ".nextTimeEvent" in text for n in specs):
        raise Unsupported("external dependency on table scheduler")
    return text.splitlines(), sorted(schedule)
