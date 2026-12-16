"""Typed discrete equation and event lowering for Rumoca schema 59.

Held values are treated as independent coordinates by the continuous reducer.
The runtime updates those coordinates atomically at a detected event. They are
read-only FMI outputs. The pre-event Jacobian is only valid within a mode.
"""

import math
from fractions import Fraction
import casadi as ca
from .frontend import Graph, Unsupported, vec, dimensions, scalars, cat_dims
from .layout import coordinates
from .reduce import replace, symbols


def graph_for(data):
    from .table_ir import lower_schedulers

    data = lower_schedulers(data)
    if data.get("ff_time_tables"):
        return HybridGraph(data)
    if data.get("ff_table_knots"):
        return HybridGraph(data)
    try:
        return Graph(data)
    except Unsupported:
        if not any(
            data[k]
            for k in (
                "discrete_value_owners",
                "discrete_real_equations",
                "event_actions",
                "clocks",
            )
        ) and not any(
            v["role"] == "input"
            and data["value_types"][v["value_type"]]["scalar"]
            in ("integer", "boolean", "enumeration")
            for v in data["variables"]
        ):
            raise
    return HybridGraph(data)


def fraction(v):
    return float(Fraction(int(v["num"]), int(v["den"])))


class HybridGraph(Graph):
    def __init__(self, raw):
        d = raw.copy()
        self.typed = {}
        self.enums = {}
        self.held_ids = set()
        self.structures = {}
        self.held = set()
        self.rules = []
        self.schedules = []
        self.relative = set()
        self.clock_ids = {
            item["variable"]: item["clock"] for item in raw["clock_ownerships"]
        }
        self.previous = raw["previous_values"]
        self.data_clocks = raw["clocks"]
        self.sampled = {
            item["variable"] for item in raw["clock_ownerships"] if item["sampled"]
        }
        self.sampling = False
        self.left = {}
        d["previous_values"] = []
        self.control = []
        self.pre_symbols = {}
        self.deadlines = []
        self.t0_only = False
        self.event_phase = False
        self.mixed = True
        variables = [v.copy() for v in raw["variables"]]
        d["variables"] = variables
        d["value_types"] = list(d["value_types"])
        types = d["value_types"]
        for k in (
            "discrete_value_owners",
            "discrete_real_equations",
            "clocks",
            "initial_discrete_values",
        ):
            d[k] = []
        d["event_actions"] = [x for x in raw["event_actions"] if "assert" in x["kind"]]
        for clock in raw["clocks"]:
            periodic = clock["kind"].get("periodic")
            if not periodic or periodic["anchor"] not in (
                "absolute",
                "simulation_start",
            ):
                raise Unsupported("derived or variable clock")
            lat = periodic["lattice"]
            interval = fraction(lat["period"])
            if interval <= 0:
                raise Unsupported("invalid clock interval")
            if periodic["anchor"] == "simulation_start":
                self.relative.add(len(self.schedules))
            self.schedules.append((fraction(lat["phase"]), interval))
        self.ticks = ca.SX.sym("ticks", len(self.schedules))
        self.initial = ca.SX.sym("initial_event")
        self.left_time = ca.SX.sym("left_time")
        self.control = ca.vertcat(self.ticks, self.initial, self.left_time)
        for ev in raw["time_events"]:
            if "deadline" in ev:
                continue
            if "instant" not in ev:
                raise Unsupported("unknown time event")
            instant = fraction(ev["instant"])
            if (instant, 0.0) not in self.schedules:
                self.schedules.append((instant, 0.0))
        self.schedules.extend(raw.get("ff_table_knots", []))
        owners = {}
        for owner in raw["discrete_value_owners"]:
            if len(owner["branches"]) != 1:
                raise Unsupported("elsewhen discrete owner")
            b = owner["branches"][0]
            if len(b["values"]) != len(owner["targets"]):
                raise Unsupported("discrete assignment arity")
            for dest, expression in zip(owner["targets"], b["values"]):
                idx = dest["variable"]
                if dest["scalar_selection"] is not None:
                    raise Unsupported("selected discrete target")
                if idx in owners:
                    raise Unsupported("ambiguous discrete assignment")
                owners[idx] = (b["activation"], expression["value"])
                if owner["structure"]:
                    self.structures[idx] = owner["structure"]
        nodes = raw["expressions"]["nodes"]
        wires = []
        for eq in raw["discrete_real_equations"]:
            r = nodes[eq["residual"]].get("binary", {})
            if r.get("operator") != "subtract":
                raise Unsupported("implicit discrete real")
            target = nodes[r["lhs"]].get("coordinate", {})
            if not isinstance(target, dict) or "discrete_real" not in target:
                raise Unsupported("discrete Real assignment target")
            j = target["discrete_real"]
            other = nodes[r["rhs"]].get("coordinate")
            if (
                eq["activation"] == "always"
                and j in self.clock_ids
                and isinstance(other, dict)
                and other.get("discrete_real") in self.clock_ids
            ):
                k = other["discrete_real"]
                if self.clock_ids[j] != self.clock_ids[k]:
                    raise Unsupported("clock alias crosses partitions")
                wires.append((j, k, r["lhs"], r["rhs"]))
                continue
            if j in owners:
                raise Unsupported("multiple discrete Real assignments")
            owners[j] = (eq["activation"], r["rhs"])
        # Connections are equalities. Orient the acyclic forest from each
        # unique driver and reject duplicate or undriven components.
        while wires:
            left = []
            for a, b, l, r in wires:
                if a in owners and b in owners:
                    raise Unsupported("multiple clock alias drivers")
                if a in owners:
                    owners[b] = ("always", l)
                elif b in owners:
                    owners[a] = ("always", r)
                else:
                    left.append((a, b, l, r))
            if len(left) == len(wires):
                raise Unsupported("undriven clock alias cycle")
            wires = left
        for owner in raw["clock_ownerships"]:
            idx = owner["variable"]
            if idx not in owners:
                raise Unsupported("clocked continuous expression")
            a, rhs = owners[idx]
            if a == "always":
                owners[idx] = ({"when": {"tick": owner["clock"]}}, rhs)
        for i, v in enumerate(variables):
            ty = types[v["value_type"]]
            role = v["role"]
            if not role.startswith("discrete") and not (
                role == "input"
                and ty["scalar"] in ("integer", "boolean", "enumeration")
            ):
                continue
            if ty["scalar"] not in ("real", "boolean", "integer", "enumeration"):
                raise Unsupported("discrete type " + ty["scalar"])
            names = coordinates(v["name"], ty["dimensions"])
            for name in names:
                self.typed[name] = ty["scalar"].title()
                if ty["scalar"] == "enumeration":
                    decl = v["attributes"].get("enumeration")
                    if (
                        not decl
                        or not decl["literals"]
                        or not decl["name"]
                        or len(set(decl["literals"])) != len(decl["literals"])
                    ):
                        raise Unsupported("incomplete enumeration type " + v["name"])
                    self.enums[name] = decl
            v["value_type"] = len(types)
            types.append(dict(ty, scalar="real"))
            if role == "input":
                continue
            if i not in owners:
                raise Unsupported("missing equation for " + v["name"])
            act, _ = owners[i]
            if act == "always":
                v["role"] = "algebraic"
                # A start on a discrete algebraic initializes its pre-value only.
                # pre() on non-held variables is rejected separately below.
                # The start cannot constrain the post-event algebraic value.
                if any(v["attributes"]["fixed"] or []):
                    v["attributes"] = dict(v["attributes"], fixed=[False])
            elif isinstance(act, dict) and "when" in act:
                v["role"] = "input"
                self.held.update(names)
                self.held_ids.add(i)
            else:
                raise Unsupported("unsupported discrete activation")
        self.owners = owners
        self.boolean_ids = {
            i
            for i, v in enumerate(raw["variables"])
            if raw["value_types"][v["value_type"]]["scalar"] == "boolean"
        }
        super().__init__(d)
        if raw.get("ff_time_tables"):
            from .table_ir import schedules

            knots = set()
            for owner in raw["ff_time_tables"]:
                if owner not in getattr(self, "table_context", {}):
                    raise Unsupported("unbound time-table schedule")
                knots.update(schedules(self.table_context[owner]))
            self.schedules.extend(sorted(knots))
        by_name = {f.name: f for f in self.fields}
        initialized = set()
        for stmt in raw["initial_discrete_values"]:
            target = stmt["target"]
            var = variables[target]
            keys = coordinates(var["name"], dimensions(self.var(target)))
            value = self.expr(stmt["value"])
            if value.numel() != len(keys):
                raise Unsupported("discrete initialization shape")
            self.t0_only |= ca.depends_on(value, self.time)
            value = ca.substitute(value, self.time, ca.SX(0.0))
            if not value.is_constant():
                raise Unsupported("dynamic initial discrete value")
            for key, v0 in zip(keys, scalars(value), strict=True):
                if key not in self.held or key in initialized:
                    raise Unsupported("ambiguous initial discrete value")
                f = by_name[key]
                if f.fixed and not ca.SX(f.start - v0).is_zero():
                    raise Unsupported("inconsistent initial discrete value")
                f.start = v0
                initialized.add(key)
        for idx, (act, value) in owners.items():
            if act == "always":
                self.eq.extend(scalars(self.var(idx) - self.rhs(idx, value)))
        self.event_phase = True
        for idx, (act, value) in owners.items():
            if act != "always":
                self.add_rule(idx, act["when"], value)
        for act in raw["event_actions"]:
            if "assert" in act["kind"]:
                continue
            if "reinitialize" not in act["kind"]:
                raise Unsupported("non-reinit event action")
            reset = act["kind"]["reinitialize"]
            self.add_rule(reset["state"], act, reset["value"])
        for ev in raw["time_events"]:
            if "deadline" in ev:
                self.deadlines.append(self.expr(ev["deadline"]))
        self.event_phase = False
        if not self.typed and not self.rules and not self.schedules:
            raise Unsupported("no explicit discrete equations")
        if self.rules:
            self.warnings.append(
                "Hybrid event support is experimental. Check the sampled and reset trajectories."
            )

    def diagnose(self):
        """Try to prove a contradictory start without solving unsupported laws.

        Only substitute literal equalities into unconditional discrete
        equations. A guard that remains symbolic yields no constraint.
        """
        literals = {}
        for e in self.eq + self.init:
            if e.is_symbolic():
                literals[e.name()] = (e, ca.SX(0))
            elif e.op() == ca.OP_SUB:
                a, b = e.dep(0), e.dep(1)
                if b.is_symbolic():
                    a, b = b, a
                if a.is_symbolic() and b.is_constant() and math.isfinite(float(b)):
                    literals[a.name()] = (a, b)
        guards = {}
        for idx, (act, expr) in self.owners.items():
            if act != "always" or self.remaining <= 0 or idx not in self.boolean_ids:
                continue
            try:
                values = self.rhs(idx, expr)
            except Unsupported:
                continue
            for x, y in zip(scalars(self.var(idx)), scalars(values), strict=True):
                test = replace(y, literals)
                if test.is_constant() and float(test) in (0, 1):
                    guards[x.name()] = (x, test)
        if guards:
            self.eq.extend(scalars(replace(vec(self.eq), guards)))
        super().diagnose()

    def rhs(self, idx, value):
        structure = self.structures.get(idx)
        dims = dimensions(self.var(idx))
        if not structure or structure["scalar_view"] == "RowMajorProjection":
            val = self.expr(value)
        elif structure["scalar_view"] == "BinderSubstitution":
            items = [
                self.expr(value, ctx) for ctx in self.domains(structure["domain"], {})
            ]
            if not all(v.is_scalar() for v in items):
                raise Unsupported("structured discrete shape")
            val = cat_dims(dims, items)
        else:
            raise Unsupported("structured discrete projection")
        if dimensions(val) != dims:
            raise Unsupported("discrete RHS shape")
        return val

    def add_rule(self, idx, act, value):
        if "tick" not in act and act["trigger"] != act["guard"]:
            raise Unsupported("priority or guarded event")
        dest = self.var(idx)

        trigger = (
            self.ticks[act["tick"]] if "tick" in act else self.condition(act["trigger"])
        )
        self.sampling = idx in self.sampled
        try:
            view = self.nodes[value].get("coordinate")
            if self.sampling and isinstance(view, dict) and "algebraic" in view:
                # A sampler breaks a potential feedback loop through a
                # hold. Resolve this continuous value before the tick.
                k = view["algebraic"]
                x = self.var(k)
                if k not in self.left:
                    self.left[k] = cat_dims(
                        dimensions(x),
                        [ca.SX.sym("left_" + v.name()) for v in scalars(x)],
                    )
                val = self.left[k]
                if dimensions(val) != dimensions(dest):
                    raise Unsupported("sample dimensions")
            else:
                val = self.rhs(idx, value)
        finally:
            self.sampling = False
        if not trigger.is_scalar():
            raise Unsupported("event shape")
        for x, y in zip(scalars(dest), scalars(val), strict=True):
            if not x.is_symbolic():
                raise Unsupported("event target")
            self.rules.append((x, trigger, y))

    def condition(self, k):
        n = self.data["conditions"][k]["node"]
        if n == "initial":
            return self.initial
        if isinstance(n, dict):
            if "clock" in n:
                return self.ticks[n["clock"]]
            for op, fn in (("and", ca.logic_and), ("or", ca.logic_or)):
                if op in n:
                    return fn(
                        self.condition(n[op]["lhs"]), self.condition(n[op]["rhs"])
                    )
        return super().condition(k)

    def transfer(self, spec, env):
        """A phase shift changes the activation lattice. At each target
        tick read the latest source sample, including the current source
        tick if coincident. The source input start applies before its first
        activation. A sample delay must be implemented by previous().
        """
        src, dst = spec["source_clock"], spec["target_clock"]
        if not self.event_phase or not (
            0 <= src < len(self.data_clocks) and 0 <= dst < len(self.data_clocks)
        ):
            raise Unsupported("transfer outside synchronous event")
        op, params = next(iter(spec["kind"].items()))
        a, b = (self.data_clocks[k]["kind"]["periodic"] for k in (src, dst))

        def exact(o, term):
            t = o["lattice"][term]
            return Fraction(int(t["num"]), int(t["den"]))

        period = exact(a, "period")
        start = exact(a, "phase")
        if op in ("super_sample", "sub_sample"):
            factor = params["factor"]
            if factor <= 0:
                raise Unsupported("invalid clock rate factor")
            period = period * factor if op == "sub_sample" else period / factor
        elif op in ("shift_sample", "back_sample"):
            counter, den = params["counter"], params["resolution"]
            if den <= 0 or counter < 0:
                raise Unsupported("invalid clock shift")
            shift = Fraction(counter, den) * period
            start += shift if op == "shift_sample" else -shift
        else:
            raise Unsupported("unsupported clock transfer " + op)
        if (
            a["anchor"] != b["anchor"]
            or period != exact(b, "period")
            or start != exact(b, "phase")
        ):
            raise Unsupported("inconsistent clock transfer lattice")
        return self.expr(spec["source"], env)

    def node(self, i, env):
        node = self.nodes[i]
        if "clock_transfer" in node:
            return self.transfer(node["clock_transfer"], env)
        c = node.get("coordinate")
        if isinstance(c, dict):
            kind, k = next(iter(c.items()))
            if kind == "clock_interval":
                if not 0 <= k < self.ticks.numel():
                    raise Unsupported("unbound periodic clock")
                return ca.SX(self.schedules[k][1])
            if kind == "previous":
                spec = self.previous[k]
                k = spec["variable"]
                if self.clock_ids.get(k) != spec["clock"]:
                    raise Unsupported("previous outside its clock partition")
                kind = "pre_discrete_value"
            if kind in ("pre_state", "pre_discrete_real", "pre_discrete_value"):
                if not self.event_phase:
                    raise Unsupported("pre outside event equation")
                x = self.var(k)
                if kind != "pre_state" and k not in self.held_ids:
                    if not self.sampling or self.owners.get(k, (None,))[0] != "always":
                        raise Unsupported("pre of non-held variable")
                    if k not in self.left:
                        self.left[k] = cat_dims(
                            dimensions(x),
                            [ca.SX.sym("left_" + v.name()) for v in scalars(x)],
                        )
                    return self.left[k]
                if k not in self.pre_symbols:
                    self.pre_symbols[k] = cat_dims(
                        dimensions(x),
                        [ca.SX.sym("old_" + v.name()) for v in scalars(x)],
                    )
                return self.pre_symbols[k]
            if kind == "discrete_real":
                return self.var(k)
        if node.get("builtin", {}).get("builtin") == "integer":
            return ca.floor(self.expr(self.args[i][0], env))
        return super().node(i, env)


def attach(p, g):
    """Resolve event dependencies after elimination, including algebraic aliases."""
    nx = len(p.states)
    fields = p.states + p.inputs
    coords = {f.sym.name(): j for j, f in enumerate(fields)}
    alias = {f.sym.name(): (f.sym, p.h[nx + i]) for i, f in enumerate(p.observed)}
    # Initial equations have already determined the fixed parameter
    # values used by the reduced continuous graph. Freeze the very same
    # values in event rules and deadlines.
    for f in g.free:
        alias[f.sym.name()] = (f.sym, ca.SX(g.parameters[f.name]))
    if g.free and any(ca.depends_on(e, g.time) for e in g.init):
        g.t0_only = True
    targets = []
    triggers = []
    values = []
    for dest, trigger, val in g.rules:
        if dest.name() not in coords:
            raise Unsupported("reinit needs an independent state")
        k = coords[dest.name()]
        if k in targets:
            raise Unsupported("conflicting event writes")
        targets.append(k)
        triggers.append(replace(trigger, alias))
        values.append(replace(val, alias))
    # Resolve current-value dependencies on held variables in topological order.
    # Direct dependencies across distinct triggers are not scheduled speculatively.
    solved = {}
    pending = set(range(len(values)))
    held = {fields[k].sym.name(): i for i, k in enumerate(targets) if k >= nx}
    while pending:
        before = len(pending)
        for i in sorted(pending):
            deps = symbols(values[i]) & held.keys()
            if deps <= solved.keys():
                # On a simultaneous tick forward the source partition's
                # new value. On other ticks use its held, pre-step value.
                writes = {}
                for d in deps:
                    source, expr = solved[d]
                    gate = triggers[held[d]]
                    if not ca.is_equal(triggers[i], gate, 20):
                        if not all(
                            any(ca.is_equal(t, k, 2) for k in scalars(g.ticks))
                            for t in (gate, triggers[i])
                        ):
                            raise Unsupported("inter-clock current-value dependency")
                        expr = ca.if_else(gate, expr, source)
                    writes[d] = (source, expr)
                values[i] = replace(values[i], writes)
                x = fields[targets[i]].sym
                if targets[i] >= nx:
                    solved[x.name()] = (x, values[i])
                pending.remove(i)
        if len(pending) == before:
            raise Unsupported("cyclic event assignment")
    old = {
        s.name(): (s, val)
        for i, arr in g.pre_symbols.items()
        for s, val in zip(scalars(arr), scalars(g.var(i)), strict=True)
    }
    if g.left:
        # The left limit of an algebraic discrete sampler input is
        # evaluated against the pre-tick snapshot, before any commits.
        for idx, markers in g.left.items():
            x = replace(g.var(idx), alias)
            if symbols(x) - {g.time.name(), *(f.sym.name() for f in fields)}:
                raise Unsupported("implicit sampled discrete value")
            # A separate runtime coordinate provides nextafter(t,-inf).
            x = ca.substitute(x, g.time, g.left_time)
            for marker, item in zip(scalars(markers), scalars(x), strict=True):
                old[marker.name()] = (marker, item)
    p.event_values = replace(vec(values), old)
    p.event_triggers = replace(vec(triggers), old)
    p.event_deadlines = replace(replace(vec(g.deadlines), alias), old)
    allowed = {f.sym.name() for f in p.inputs if f.name in g.held}
    if not symbols(p.event_deadlines) <= allowed:
        raise Unsupported("deadline must be constant between events")
    p.event_control = g.control
    p.stats["hybrid"] = {
        "deadlines": len(g.deadlines),
        "t0_only": bool(g.t0_only),
        "held": sorted(g.held),
        "types": g.typed,
        "enums": g.enums,
        "schedules": g.schedules,
        "relative_clocks": sorted(g.relative),
        "targets": targets,
        "periodic": g.ticks.numel(),
    }
    p.stats["input_names"] = [f.name for f in p.inputs if f.name not in g.held]
    p.stats["inputs"] = len(p.stats["input_names"])
    return p


def defines(p, names):
    m = p.stats.get("hybrid")
    if m is None:
        return "#define HYBRID 0"

    def array(seq):
        return "{" + (",".join(map(str, seq)) or "0") + "}"

    kinds = {"Real": 0, "Integer": 1, "Boolean": 2, "Enumeration": 1}
    clocks = m["schedules"]
    return "\n".join(
        "#define " + k + " " + str(v)
        for k, v in {
            "HYBRID": 1,
            "DEADLINES": m["deadlines"],
            "INIT_AT_ZERO": int(m["t0_only"]),
            "RULES": len(m["targets"]),
            "SCHEDULES": len(clocks),
            "PERIODIC": m["periodic"],
            "DESTINATIONS": array(m["targets"]),
            "CLOCK_RELATIVE": array(
                int(i in m["relative_clocks"]) for i in range(len(clocks))
            ),
            "CLOCK_STARTS": array(format(v[0], ".17g") for v in clocks),
            "CLOCK_PERIODS": array(format(v[1], ".17g") for v in clocks),
            "ENUM_LIMITS": array(
                len(m["enums"][n]["literals"]) if n in m["enums"] else 0 for n in names
            ),
            "VALUE_TYPES": array(kinds[m["types"].get(n, "Real")] for n in names),
            "HELD_VALUES": array(int(n in m["held"]) for n in names),
        }.items()
    )
