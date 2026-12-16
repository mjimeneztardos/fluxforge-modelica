"""Validate Rumoca schema 59 and scalarize it into a residual graph.

No execution of code generated from model source. All expression operators are
explicitly dispatched. Values in the elaborator are scalar or matrix SX objects.
"""

import itertools as it
import math
import operator as op
from dataclasses import dataclass
from pathlib import Path

import casadi as ca
import rumoca


from .errors import Unsupported
from .functions import FunctionCompiler, Record
from . import layout


def vec(xs):
    return ca.vertcat(*xs) if len(xs) else ca.SX.zeros(0, 1)


def scalars(x):
    return ca.vertsplit(ca.vec(x.T)) if x.numel() else []


def dimensions(a):
    if hasattr(a, "ff_dims"):
        return a.ff_dims
    if a.is_scalar():
        return ()
    return (a.size1(),) if a.size2() == 1 else a.shape


def shaped(a, dims):
    dims = layout.checked(dims)
    if a.numel() != math.prod(dims):
        raise Unsupported("array element count")
    if dims:
        a = ca.SX(a)
        a.ff_dims = dims
    return a


def cat_dims(dims, xs):
    dims = layout.checked(dims)
    if len(xs) != math.prod(dims):
        raise Unsupported("array shape mismatch")
    if not dims:
        return xs[0]
    a = vec(xs)
    if len(dims) == 2:
        a = ca.reshape(a, dims[1], dims[0]).T
    return shaped(a, dims)


def integer(x):
    if not x.is_scalar() or not x.is_constant() or not float(x).is_integer():
        raise Unsupported("nonconstant or invalid subscript")
    return int(float(x))


def select(test, a, b):
    if isinstance(a, str) or isinstance(b, str):
        if a == b:
            return a
        raise Unsupported("runtime string choice")
    if isinstance(a, Record) and isinstance(b, Record) and a.type_id == b.type_id:
        return Record(
            a.type_id,
            tuple(
                select(test, u, v) for u, v in zip(a.members, b.members, strict=True)
            ),
        )
    if isinstance(a, Record) or isinstance(b, Record):
        raise Unsupported("conditional record type")
    return shaped(ca.if_else(test, a, b), dimensions(a) or dimensions(b))


def index(a, kinds, ev, update=None):
    dims = dimensions(a)
    if len(kinds) > len(dims):
        raise Unsupported("too many subscripts")
    # Symbolic scalar reads and writes in a specialized array. Use a
    # guarded selection, never an unchecked C offset. Invalid indices
    # yield a non-finite value so the FMI host can reject the evaluation.
    if (
        dims
        and len(dims) == len(kinds)
        and all(isinstance(s["kind"], dict) and "index" in s["kind"] for s in kinds)
    ):
        indices = [ev(s["kind"]["index"]) for s in kinds]
        if any(not i.is_constant() for i in indices):
            if a.numel() > 512 or any(not i.is_scalar() for i in indices):
                raise Unsupported("oversized dynamic subscript")
            if update is not None and dimensions(update):
                raise Unsupported("expected scalar subscript assignment")
            valid = ca.SX(1)
            offset = ca.SX(0)
            for d, i in zip(dims, indices):
                valid = ca.logic_and(
                    valid, ca.logic_and(ca.logic_and(i >= 1, i <= d), i == ca.floor(i))
                )
                offset = offset * d + i - 1
            if update is None:
                result = ca.SX(0)
                for j, item in enumerate(scalars(a)):
                    result += ca.if_else(j == offset, item, 0)
                return ca.if_else(valid, result, ca.SX.nan())
            return cat_dims(
                dims,
                [
                    ca.if_else(
                        valid, ca.if_else(j == offset, update, item), ca.SX.nan()
                    )
                    for j, item in enumerate(scalars(a))
                ],
            )
    out = []
    selectors = []
    for axis, d in enumerate(dims):
        spec = kinds[axis]["kind"] if axis < len(kinds) else "whole"
        if spec == "whole":
            selectors.append(())
            out.append(d)
        elif "index" in spec:
            selectors.append((integer(ev(spec["index"])),))
        elif "slice" in spec:
            part = ev(spec["slice"])
            if len(dimensions(part)) != 1:
                raise Unsupported("expected vector slice")
            selectors.append(tuple(map(integer, scalars(part))))
            out.append(part.numel())
        else:
            raise Unsupported("invalid subscript")
    if 0 in out:
        if any(i < 1 or i > d for d, s in zip(dims, selectors) for i in s):
            raise Unsupported("subscript out of bounds")
        if update is not None:
            if dimensions(update) != tuple(out):
                raise Unsupported("empty update shape")
            return a
        return cat_dims(out, [])
    offsets = layout.project(dims, selectors)
    flat = ca.vec(a.T)
    if update is not None:
        if dimensions(update) != tuple(out) or len(set(offsets)) != len(offsets):
            raise Unsupported("array assignment shape or duplicate destination")
        flat = ca.SX(flat)
        flat[list(offsets)] = ca.vec(update.T)
        return shaped(ca.reshape(flat, a.size2(), a.size1()).T, dims)
    if not out:
        return flat[offsets[0]]
    data = flat[list(offsets)]
    if len(out) == 2:
        data = ca.reshape(data, out[1], out[0]).T
    return shaped(data, out)


def stack(dims, values):
    if not values:
        return cat_dims(dims, [])
    item = dimensions(values[0])
    if any(dimensions(v) != item for v in values):
        raise Unsupported("ragged array")
    layout.checked((*dims, *item))
    return cat_dims((*dims, *item), [s for v in values for s in scalars(v)])


def binder_ranges(domain):
    ranges = []
    for b in domain["domain"]["binders"]:
        step = b["step"]
        if not step:
            raise Unsupported("zero loop stride")
        ranges.append(range(b["lower"], b["upper"] + (1 if step > 0 else -1), step))
    layout.checked(tuple(map(len, ranges)))
    return ranges


def load(path, name, msl=None, libraries=(), parameters=None):
    paths = list(map(str, libraries))
    if msl:
        paths += [
            str(Path(msl).resolve() / p)
            for p in ("Modelica", "Complex.mo", "ModelicaServices")
        ]
    session = rumoca.Session(roots=paths)
    model = session.load(Path(path).resolve(), model=name)
    if parameters:
        model = model.with_params(recompile=True, **parameters)
    ir = model.to_dict("dae")
    if ir["schema_version"] != 59:
        raise Unsupported("use rumoca==0.11.1 for DAE schema 59")
    return ir["storage"]


def multiply(a, b):
    left, right = dimensions(a), dimensions(b)
    if not left or not right:
        return shaped(a * b, left or right)
    if max(len(left), len(right)) > 2 or left[-1] != right[0]:
        raise Unsupported("matrix product dimensions")
    if len(left) == len(right) == 1:
        return ca.dot(a, b)
    if len(left) == 1:
        return shaped((a.T @ b).T, (right[-1],))
    return shaped(a @ b, left[:-1] + right[1:])


def outer_product(a, b):
    """Modelica outerProduct always returns a matrix, including singleton axes."""
    left, right = dimensions(a), dimensions(b)
    if len(left) != 1 or len(right) != 1:
        raise Unsupported("outerProduct requires two vectors")
    dims = layout.checked(left + right)
    return shaped(ca.vec(a) @ ca.vec(b).T, dims)


def constant_array(value, *dims):
    ds = layout.checked(tuple(map(integer, dims)))
    if not value.is_scalar():
        raise Unsupported("array fill argument")
    return shaped(ca.SX.ones(*(ds if len(ds) == 2 else (math.prod(ds), 1))) * value, ds)


def array_size(x, axis=None):
    dims = dimensions(x)
    if axis is None:
        return cat_dims((len(dims),), [ca.SX(i) for i in dims])
    n = integer(axis)
    if n < 1 or n > len(dims):
        raise Unsupported("size axis")
    return ca.SX(dims[n - 1])


def concatenate(axis, *xs):
    value = (ca.vertcat if axis == 1 else ca.horzcat)(*xs)
    return shaped(value, value.shape)


def identity(n):
    size = integer(n)
    dims = layout.checked((size, size))
    return shaped(ca.SX.eye(size), dims)


BINARY = {
    "add": op.add,
    "subtract": op.sub,
    "divide": op.truediv,
    "multiply": multiply,
    "power": op.pow,
    "less": op.lt,
    "less_equal": op.le,
    "greater": op.gt,
    "greater_equal": op.ge,
    "equal": op.eq,
    "not_equal": op.ne,
    "and": ca.logic_and,
    "or": ca.logic_or,
    "element_multiply": op.mul,
    "elementwise_multiply": op.mul,
    "elementwise_divide": op.truediv,
    "elementwise_power": op.pow,
    "element_divide": op.truediv,
    "element_power": op.pow,
}
BUILTIN = {
    k: getattr(ca, k)
    for k in (
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "atan2",
        "sinh",
        "cosh",
        "tanh",
        "exp",
        "log",
        "log10",
        "sqrt",
        "sign",
        "transpose",
        "floor",
        "ceil",
    )
}


def as_vector(a):
    if sum(d > 1 for d in dimensions(a)) > 1:
        raise Unsupported("vector requires one nonsingleton axis")
    return shaped(ca.vec(a), (a.numel(),))


def linspace(a, b, n):
    count = integer(n)
    if not 2 <= count <= layout.LIMIT:
        raise Unsupported("invalid linspace length")
    return shaped(ca.linspace(a, b, count), (count,))


BUILTIN.update(
    zeros=lambda *dims: constant_array(ca.SX(0), *dims),
    ones=lambda *dims: constant_array(ca.SX(1), *dims),
    fill=constant_array,
    size=array_size,
    identity=identity,
    diagonal=ca.diag,
    integer=ca.floor,
    promoted_cat1=lambda *xs: concatenate(1, *xs),
    promoted_cat2=lambda *xs: concatenate(2, *xs),
    outer_product=outer_product,
    cross=ca.cross,
    skew=ca.skew,
    div=lambda a, b: ca.sign(a / b) * ca.floor(ca.fabs(a / b)),
    rem=ca.fmod,
    product=lambda a: math.prod(scalars(a)),
    vector=as_vector,
    linspace=linspace,
    abs=ca.fabs,
    no_event=lambda x: x,
    smooth=lambda order, x: x,
    min=lambda *xs: ca.mmin(xs[0]) if len(xs) == 1 else ca.fmin(*xs),
    max=lambda *xs: ca.mmax(xs[0]) if len(xs) == 1 else ca.fmax(*xs),
    sum=lambda x: ca.sum1(ca.vec(x)),
    homotopy=lambda actual, simple: actual,
    semi_linear=lambda v, p, n: ca.if_else(v >= 0, p * v, n * v),
    mod=lambda a, b: a - b * ca.floor(a / b),
)


@dataclass
class Field:
    name: str
    sym: ca.SX
    role: str
    output: bool
    fixed: bool
    start: object
    unit: str
    select: str


class Graph(FunctionCompiler):
    select = staticmethod(select)

    def charge(self):
        self.remaining -= 1
        if self.remaining < 0:
            raise Unsupported("symbolic expansion budget exceeded")

    def __init__(self, data):
        self.data = data
        self.remaining = 2_000_000
        self.calls = []
        self.native_calls = {}
        self.time = ca.SX.sym("time")
        self.fields = []
        self.warnings = []
        self.parameters = {}
        self.static = {}
        self.free = []
        self.eq = []
        self.init = []
        self.assertions = []
        self.der = {}
        self.arr = {}
        self.darr = {}
        self.busy = set()
        self.variables = data["variables"]
        e = data["expressions"]
        self.nodes = e["nodes"]
        self.args = {}
        self.subs = {}
        off = sub = 0
        for i, n in enumerate(self.nodes):
            tag, a = next(iter(n.items()))
            if not isinstance(a, dict):
                continue
            if "operand_count" in a:
                count = a["operand_count"]
                self.args[i] = e["operands"][off : off + count]
                off += count
            if "subscript_count" in a:
                count = a["subscript_count"]
                self.subs[i] = e["subscripts"][sub : sub + count]
                sub += count
        if off != len(e["operands"]) or sub != len(e["subscripts"]):
            raise Unsupported("unexpected operand table")
        for key in (
            "discrete_real_equations",
            "previous_values",
            "model_event_transactions",
            "clocks",
            "delays",
            "initial_discrete_values",
            "terminals",
        ):
            if data[key]:
                raise Unsupported("hybrid feature " + key)
        # An unconditional scalar literal is constant even when declared
        # Boolean/Integer. Reject event-dependent or externally visible data.
        for owner in data.get("discrete_value_owners", []):
            targets, branches = owner["targets"], owner["branches"]
            if (
                len(targets) != 1
                or len(branches) != 1
                or branches[0]["activation"] != "always"
            ):
                raise Unsupported("event-dependent discrete equation")
            dest = targets[0]
            idx = dest["variable"]
            var = self.variables[idx]
            values = branches[0]["values"]
            if (
                dest["scalar_selection"] is not None
                or len(values) != 1
                or idx in self.arr
                or var["attributes"]["causality"] in ("input", "output")
                or self.data["value_types"][var["value_type"]]["dimensions"]
            ):
                raise Unsupported("nonconstant or exposed discrete value")
            node = self.nodes[values[0]["value"]]
            lit = node.get("literal", {})
            if not ("boolean" in lit or "integer" in lit):
                raise Unsupported("dynamic discrete expression")
            self.arr[idx] = ca.SX(float(next(iter(lit.values()))))
        if any(
            v["role"].startswith("discrete") and i not in self.arr
            for i, v in enumerate(self.variables)
        ):
            raise Unsupported("discrete variables")
        if data["relations"] or data["time_events"]:
            self.warnings.append(
                "Piecewise relations evaluated at RK stages without root localization."
            )
        attrs = []
        for i, v in enumerate(self.variables):
            r = v["role"]
            a = v["attributes"]
            dtype = data["value_types"][v["value_type"]]
            dims = dtype["dimensions"]
            if i in self.arr:
                continue
            if r in ("constant", "parameter") and a["fixed"] != [False]:
                continue
            if (
                r not in ("parameter", "state", "input", "algebraic", "output")
                or dtype["scalar"] != "real"
            ):
                raise Unsupported(f"{r} {dtype['scalar']} variable {v['name']}")
            syms = []
            ds = []
            for k, name in enumerate(layout.coordinates(v["name"], dims)):
                ident = len(self.fields)
                sym = ca.SX.sym("v" + str(ident))
                syms.append(sym)
                if r == "state":
                    ds.append(ca.SX.sym("d" + str(ident)))
                    self.der[sym.name()] = ds[-1]
                fixed = a["fixed"] or [False]
                field = Field(
                    name,
                    sym,
                    r,
                    a["causality"] == "output" or r == "output",
                    fixed[0 if len(fixed) == 1 else k],
                    0.0,
                    a["unit"],
                    a["state_select"],
                )
                self.fields.append(field)
                attrs.append((field, a, k))
                if r == "parameter":
                    self.free.append(field)
            self.arr[i] = cat_dims(dims, syms)
            if ds:
                self.darr[i] = cat_dims(dims, ds)
        for f, a, k in attrs:
            if a.get("enumeration") and a["start"] is None:
                f.start = 1.0
            if a["start"] is not None:
                st = self.expr(a["start"])
                f.start = st if st.is_scalar() else scalars(st)[k]
        failure = None
        for typ, out in [("initialization", self.init), ("continuous", self.eq)]:
            for operation in data[typ + "_equation_operations"]:
                kind, arg = next(iter(operation.items()))
                try:
                    if kind == "residual":
                        out.extend(scalars(self.expr(arg["residual"])))
                    elif kind == "structured":
                        if arg["scalar_view"] == "RowMajorProjection":
                            for body in arg["bodies"]:
                                out.extend(scalars(self.expr(body)))
                        elif arg["scalar_view"] == "BinderSubstitution":
                            for env in self.domains(arg["domain"], {}):
                                for body in arg["bodies"]:
                                    out.extend(scalars(self.expr(body, env)))
                        else:
                            raise Unsupported(
                                "loop projection " + str(arg["scalar_view"])
                            )
                    else:
                        raise Unsupported("equation " + kind)
                except Unsupported as reason:
                    if not self.init or self.remaining <= 0:
                        raise
                    if failure is None:
                        failure = reason
        if failure is not None:
            # Independent equalities can prove a contradictory initialization
            # even if a different constitutive law cannot be expanded. Never
            # return or lower the incomplete graph.
            self.diagnose()
            raise failure
        for act in data["event_actions"]:
            if "assert" not in act["kind"]:
                raise Unsupported("event action " + str(act["kind"])[:80])
            guard = self.condition(act["guard"])
            trigger = self.condition(act["trigger"])
            self.assertions.append(ca.logic_and(trigger, guard))
        if not self.fields:
            raise Unsupported("empty model")

    def diagnose(self):
        from .reduce import check_initial_aliases

        check_initial_aliases(self)

    def condition(self, k):
        node = self.data["conditions"][k]["node"]
        if node == "always":
            return ca.SX(1)
        if node == "never":
            return ca.SX(0)
        if isinstance(node, dict):
            if "discrete" in node:
                return self.expr(node["discrete"])
            if "not" in node:
                return ca.logic_not(self.condition(node["not"]))
            if "relation" in node:
                rel = self.data["relations"][node["relation"]]["relation"]
                return self.expr(rel["expression"])
        raise Unsupported("assertion guard " + str(node))

    def domains(self, k, env):
        dom = self.data["domains"][k]
        for inds in it.product(*binder_ranges(dom)):
            self.charge()
            yield {**env, **{("b", k, j): ca.SX(i) for j, i in enumerate(inds)}}

    def var(self, i):
        if i in self.arr:
            return self.arr[i]
        v = self.variables[i]
        if i in self.busy:
            raise Unsupported("cyclic parameter " + v["name"])
        self.busy.add(i)
        a = v["attributes"]
        if a["binding"] is None:
            raise Unsupported("unbound parameter " + v["name"])
        try:
            val = self.expr(a["binding"])
        finally:
            self.busy.remove(i)
        if not isinstance(val, (Record, str)) and val.is_scalar() and val.is_constant():
            self.parameters[v["name"]] = float(val)
        self.arr[i] = val
        return val

    def expr(self, i, env=None):
        if env is None:
            env = {}
        if i in env:
            return env[i]
        if i in self.static:
            return self.static[i]
        self.charge()
        val = self.node(i, env)
        if not env:
            self.static[i] = val
        else:
            env[i] = val
        return val

    def node(self, i, env):
        tag, x = next(iter(self.nodes[i].items()))

        def ev(j):
            return self.expr(j, env)

        if tag == "coordinate":
            if x == "time":
                return self.time
            if isinstance(x, str):
                raise Unsupported("coordinate " + x)
            k, j = next(iter(x.items()))
            if k == "condition":
                return self.condition(j)
            if k == "derivative":
                return self.darr[j]
            if k == "binder":
                return env["b", j["domain"], j["ordinal"]]
            if k == "function_parameter":
                return env["p", j["function"], j["ordinal"]]
            if k in (
                "parameter",
                "constant",
                "state",
                "algebraic",
                "input",
                "discrete_value",
            ):
                return self.var(j)
            raise Unsupported("coordinate " + k)
        if tag == "literal":
            ty, value = next(iter(x.items()))
            if ty == "string":
                return value
            if ty not in ("real", "integer", "boolean", "enumeration"):
                raise Unsupported("literal " + ty)
            return ca.SX(float(value))
        if tag == "binary":
            fn = BINARY.get(x["operator"])
            if not fn:
                raise Unsupported("operator " + x["operator"])
            a, b = ev(x["lhs"]), ev(x["rhs"])
            if isinstance(a, str) or isinstance(b, str):
                if not isinstance(a, str) or not isinstance(b, str):
                    raise Unsupported("mixed string operation")
                if fn is op.add and len(a) + len(b) <= 1_000_000:
                    return a + b
                if fn in (op.eq, op.ne):
                    return ca.SX(fn(a, b))
                raise Unsupported("string operation")
            if fn is multiply:
                return multiply(a, b)
            da, db = dimensions(a), dimensions(b)
            if da and db and da != db:
                raise Unsupported("incompatible array dimensions")
            return shaped(fn(a, b), da or db)
        if tag == "unary":
            arg = ev(x["operand"])
            result = {
                "negate": op.neg,
                "not": ca.logic_not,
                "positive": lambda a: a,
                "plus": lambda a: a,
            }[x["operator"]](arg)
            return shaped(result, dimensions(arg))
        if tag == "array_update":
            return index(ev(x["base"]), self.subs[i], ev, ev(x["value"]))
        if tag == "runtime_quotient_owner":
            if x["builtin"] not in ("div", "mod", "rem"):
                raise Unsupported("runtime quotient kind")
            return BUILTIN[x["builtin"]](ev(x["lhs"]), ev(x["rhs"]))
        if tag == "index":
            return index(ev(x["base"]), self.subs[i], ev)
        if tag == "range":
            lo, hi = (
                integer(ev(x["start_expression"])),
                integer(ev(x["stop_expression"])),
            )
            step = (
                1
                if x.get("explicit_step_expression") is None
                else integer(ev(x["explicit_step_expression"]))
            )
            if not step:
                raise Unsupported("zero range stride")
            values = range(lo, hi + (1 if step > 0 else -1), step)
            dims = layout.checked((len(values),))
            return cat_dims(dims, [ca.SX(j) for j in values])
        if tag == "comprehension":
            dom = x["domain"]
            dims = tuple(map(len, binder_ranges(self.data["domains"][dom])))
            frame = {
                k: v
                for k, v in env.items()
                if isinstance(k, tuple) and k[0] in ("b", "p", "v")
            }
            return stack(
                dims, [self.expr(x["body"], ctx) for ctx in self.domains(dom, frame)]
            )
        if tag == "record":
            ty = self.data["value_types"][x["value_type"]]
            if ty["dimensions"] or len(self.args[i]) != len(ty["record_fields"]):
                raise Unsupported("record shape or arity")
            return Record(x["value_type"], tuple(map(ev, self.args[i])))
        if tag == "field":
            v = ev(x["base"])
            if not isinstance(v, Record) or not 0 <= x["field"] < len(v.members):
                raise Unsupported("invalid record field")
            return v.members[x["field"]]
        if tag == "assigned_parameter":
            key = ("p", x["function"], x["ordinal"])
            if key not in env or env[key] is None:
                raise Unsupported("unassigned function parameter")
            return env[key]
        if tag == "pass_assigned":
            # Only forward a resolved value. ev() must prove initialization,
            # including the record and its members, before anything is passed.
            operand = x["operand"]
            if not ({"field", "function_value"} & self.nodes[operand].keys()):
                raise Unsupported("unresolved assignment source")
            return ev(operand)
        if tag == "function_value":
            key = ("v", x["function"], x["value"])
            if key not in env:
                raise Unsupported("uninitialized function value")
            return env[key]
        if tag == "conditional":
            args = self.args[i]

            def branch(js):
                if len(js) == 1:
                    return ev(js[0])
                test = ev(js[0])
                if test.is_constant():
                    return ev(js[1]) if bool(test) else branch(js[2:])
                return select(test, ev(js[1]), branch(js[2:]))

            return branch(args)
        if tag == "array":
            items = [ev(j) for j in self.args[i]]
            return stack((len(items),), items)
        if tag == "builtin":
            fn = BUILTIN.get(x["builtin"])
            if fn is None:
                raise Unsupported("builtin " + x["builtin"])
            return fn(*(ev(j) for j in self.args[i]))
        if tag == "call":
            return self.call(x, env)
        raise Unsupported("node " + tag)
