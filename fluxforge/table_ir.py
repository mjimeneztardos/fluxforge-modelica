"""Specialize standard MSL external tables in schema 59, using their bound
component parameters. No pointer from the elaborator is ever dereferenced.
"""

from functools import lru_cache
import re
import casadi as ca
import numpy as np
import rumoca
from .errors import Unsupported
from .frontend import Graph, integer, dimensions, scalars
from .tables import interp, interp2, time_expr, SMOOTH, EXTRA
from .resources import table_matrix

TABLE = re.compile(
    r"Modelica\.Blocks\.Tables\.Internal\.get(Table1D|Table2D|TimeTable)Value(?:NoDer2?)?"
)


@lru_cache(maxsize=64)
def expression(text, dim):
    if len(text) > 2_000_000:
        raise Unsupported("table expression budget")
    decl = "input Real u;" + (" input Real v;" if dim == 2 else "")
    model = (
        "model LiteralTable "
        + decl
        + " output Real y; equation y="
        + text
        + "; end LiteralTable;"
    )
    data = rumoca.Session().loads(model, model="LiteralTable").to_dict("dae")["storage"]
    g = Graph(data)
    fields = {f.name: f.sym for f in g.fields}
    if len(g.eq) != 1 or g.assertions or g.init:
        raise Unsupported("unexpected interpolant")
    y = fields["y"]
    slope = ca.jacobian(g.eq[0], y)
    if not slope.is_constant() or abs(float(slope)) != 1:
        raise Unsupported("implicit interpolant")
    sol = -ca.substitute(g.eq[0], y, ca.SX(0)) / slope
    return ca.Function(
        "table_lookup", [fields[n] for n in ("u", "v")[:dim]], [sol], {"cse": True}
    )


def lookup(g, call, env, name):
    match = TABLE.fullmatch(name)
    bound = re.fullmatch(
        r"Modelica\.Blocks\.Tables\.Internal\.get(Table1DAbscissaU|Table2DAbscissaU|TimeTableT)(min|max)",
        name,
    )
    if (
        not (match or bound)
        or call.get("derivative") is not None
        or call["output"] != 0
    ):
        raise Unsupported("unsupported external table function " + name)
    kind = match[1] if match else "bound"
    args = g.args[call["owner"]]
    if len(args) != (1 if bound else 5 if kind == "TimeTable" else 3):
        raise Unsupported("table argument count")
    index = g.nodes[args[0]].get("coordinate", {})
    if not isinstance(index, dict) or "parameter" not in index:
        raise Unsupported("table handle")
    handle = g.variables[index["parameter"]]["name"]
    if not handle.endswith(".tableID"):
        raise Unsupported("unrecognized table declaration")
    owner = handle[:-8]
    if not hasattr(g, "table_context"):
        g.table_context = {}
    if owner not in g.table_context:
        g.table_context[owner] = Table(g, owner)
    table = g.table_context[owner]
    if bound:
        matrix = table.data
        if bound[1].startswith("Table2D"):
            if min(matrix.shape) < 2:
                raise Unsupported("table axis length")
            j = 1 if bound[2] == "min" else -1
            return ca.SX([matrix[j, 0], matrix[0, j]])
        return ca.SX(matrix[0 if bound[2] == "min" else -1, 0])
    a, b = (g.expr(i, env) for i in args[1:3])
    if kind == "Table2D":
        if table.method == "ContinuousDerivative":
            warning = "Bicubic second derivatives may differ from MSL at knots or under extrapolation."
            if warning not in g.warnings:
                g.warnings.append(warning)
        text = interp2("u", "v", table.data, table.method, table.extra)
        return expression(text, 2)(a, b)
    col = integer(a)
    if col < 1 or col > len(table.columns):
        raise Unsupported("table output column")
    col = table.columns[col - 1] - 1
    if not 1 <= col < table.data.shape[1]:
        raise Unsupported("table source column")
    x, y = table.data[:, 0], table.data[:, col]
    if kind == "TimeTable":
        if owner not in g.data.get("ff_time_tables", []):
            raise Unsupported("unknown time table scheduler")
        for i, tag in zip(
            args[2:], ("algebraic", "discrete_real", "pre_discrete_real"), strict=True
        ):
            item = g.nodes[i].get("coordinate", {})
            target = owner + (
                ".timeScaled" if tag == "algebraic" else ".nextTimeEventScaled"
            )
            if (
                not isinstance(item, dict)
                or tag not in item
                or g.variables[item[tag]]["name"] != target
            ):
                raise Unsupported("unexpected time table accessor")
        text = time_expr("u", x, y, table.method, table.extra, table.start, table.shift)
    else:
        text = interp("u", x, y, table.method, table.extra)
    return expression(text, 1)(b)


class Table:
    def __init__(self, g, owner):
        members = {
            v["name"][len(owner) + 1 :]: i
            for i, v in enumerate(g.variables)
            if v["name"].startswith(owner + ".") and v["role"] == "parameter"
        }

        def get(name):
            if name not in members:
                raise Unsupported("missing standard table parameter " + name)
            return g.var(members[name])

        if integer(get("tableOnFile")):
            self.data = table_matrix(
                g.data,
                get("fileName"),
                get("tableName"),
                get("delimiter"),
                integer(get("nHeaderLines")),
            )
        else:
            array = get("table")
            if not array.is_constant() or len(dimensions(array)) != 2:
                raise Unsupported("table must be a constant matrix")
            self.data = np.asarray(ca.DM(array), dtype=float)
        if (
            self.data.ndim != 2
            or self.data.size > (8192 if "columns" in members else 2048)
            or not self.data.size
            or not np.isfinite(self.data).all()
        ):
            raise Unsupported("invalid or oversized standard table")
        self.columns = (
            [integer(c) for c in scalars(get("columns"))]
            if "columns" in members
            else []
        )
        kind = integer(get("smoothness"))
        ext = integer(get("extrapolation"))
        if not 1 <= kind <= len(SMOOTH) or not 1 <= ext <= 3:
            raise Unsupported("table interpolation or extrapolation")
        self.method = SMOOTH[kind - 1]
        self.extra = (*EXTRA, "Periodic")[ext - 1]
        if "startTime" in members:
            self.events = (
                integer(get("timeEvents"))
                if self.method == SMOOTH[0]
                else (1 if self.method == SMOOTH[2] else 3)
            )
            self.scale = float(get("timeScale"))
            if not self.scale > 0:
                raise Unsupported("table time scale")
            self.start = float(get("startTime")) / self.scale
            self.shift = float(get("shiftTime")) / self.scale


def schedules(table):
    import math

    scale, start, shift = table.scale, table.start, table.shift
    x = table.data[:, 0]
    period = scale * (x[-1] - x[0]) if table.extra == "Periodic" else 0.0
    knots = {(start * scale, 0.0)}
    if table.events != 3:
        for i, t in enumerate(x):
            if table.events == 2 and i not in (0, len(x) - 1) and t != x[i - 1]:
                continue
            when = scale * (t + shift)
            if period > 0:
                when += math.ceil((start * scale - when) / period) * period
            if when >= start * scale:
                knots.add((float(when), float(period)))
    return knots


def lower_schedulers(raw):
    """Replace the pair of private MSL time-table equations with a knot list.
    References outside the recognized accessors become unbound and fail.
    """
    prefix = "Modelica.Blocks.Tables.Internal.getNextTimeEvent"
    if not any(f["name"] == prefix for f in raw["functions"]):
        return raw
    variables = raw["variables"].copy()
    nodes = raw["expressions"]["nodes"]
    names = {v["name"]: j for j, v in enumerate(variables)}
    rhs = {}
    for eq in raw["discrete_real_equations"]:
        b = nodes[eq["residual"]].get("binary", {})
        if b.get("operator") != "subtract":
            continue
        dest = nodes[b["lhs"]].get("coordinate", {})
        if not isinstance(dest, dict) or "discrete_real" not in dest:
            continue
        k = dest["discrete_real"]
        if k in rhs:
            raise Unsupported("multiple discrete Real assignments")
        rhs[k] = (eq, b["rhs"])

    def coord(id, tag, k):
        return nodes[id].get("coordinate") == {tag: k}

    # Decode only the operands of the scheduling calls and conditionals.
    op = {}
    off = 0
    for j, n in enumerate(nodes):
        item = next(iter(n.values()))
        size = item.get("operand_count", 0) if isinstance(item, dict) else 0
        if size:
            op[j] = raw["expressions"]["operands"][off : off + size]
        off += size
    removed = set()
    owners = []
    for scaled, (eq, i) in rhs.items():
        call = nodes[i].get("call")
        if not call or raw["functions"][call["function"]]["name"] != prefix:
            continue
        name = variables[scaled]["name"]
        suffix = ".nextTimeEventScaled"
        if not name.endswith(suffix):
            raise Unsupported("time-table scheduler target")
        base = name[: -len(suffix)]
        idx = names[base + ".nextTimeEvent"]
        other, j = rhs[idx]
        guard = (
            eq["activation"].get("when", {})
            if isinstance(eq["activation"], dict)
            else {}
        )

        def require(x):
            if not x:
                raise Unsupported("nonstandard table scheduler")

        require(
            other["activation"] == eq["activation"]
            and "trigger" in guard
            and guard["trigger"] == guard["guard"]
        )
        c = raw["conditions"][guard["trigger"]]["node"]
        require(isinstance(c, dict) and "any_rise" in c)
        arms = c["any_rise"]
        rel = raw["conditions"][arms["lhs"]]["node"]
        require(
            raw["conditions"][arms["rhs"]]["node"] == "initial" and "relation" in rel
        )
        relation = nodes[
            raw["relations"][rel["relation"]]["relation"]["expression"]
        ].get("binary", {})
        require(
            relation.get("operator") == "greater_equal"
            and nodes[relation["lhs"]].get("coordinate") == "time"
            and coord(relation["rhs"], "pre_discrete_real", idx)
        )
        handle, t = op[i]
        require(
            coord(handle, "parameter", names[base + ".tableID"])
            and coord(t, "algebraic", names[base + ".timeScaled"])
        )
        require("conditional" in nodes[j] and len(op[j]) == 3)
        pred, value, inf = op[j]
        cond = nodes[pred].get("binary", {})
        require(
            cond.get("operator") == "less"
            and coord(cond["lhs"], "discrete_real", scaled)
        )
        require(
            nodes[inf].get("literal", {}).get("real", 0) > 1e300
            and nodes[inf] == nodes[cond["rhs"]]
        )
        prod = nodes[value].get("binary", {})
        require(
            prod.get("operator") == "multiply"
            and coord(prod["lhs"], "discrete_real", scaled)
            and coord(prod["rhs"], "parameter", names[base + ".timeScale"])
        )
        removed.update((idx, scaled))
        owners.append(base)
        for k in (idx, scaled):
            v = variables[k]
            require(v["attributes"]["causality"] != "output")
            variables[k] = dict(
                v,
                role="parameter",
                attributes=dict(v["attributes"], fixed=[True], binding=None),
            )
    if not owners:
        return raw
    discard = {rhs[k][0]["residual"] for k in removed}
    eqs = [eq for eq in raw["discrete_real_equations"] if eq["residual"] not in discard]
    events = [
        ev
        for ev in raw["time_events"]
        if "deadline" not in ev
        or not any(coord(ev["deadline"], "pre_discrete_real", k) for k in removed)
    ]
    return dict(
        raw,
        variables=variables,
        discrete_real_equations=eqs,
        time_events=events,
        ff_time_tables=owners,
    )
