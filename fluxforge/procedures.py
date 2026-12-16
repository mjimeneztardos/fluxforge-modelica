"""Lower structured schema-59 function control flow to C99.

Expression kernels are symbolic SSA graphs. A call executes the generated
C loop on the primal path, or propagates one tangent along the same path.
"""

import casadi as ca
from .errors import Unsupported
from pathlib import Path
from .frontend import vec
from .native_calls import shape, flatten, unpack, width


def needs_loop(stmts):
    for stmt in stmts:
        if "for" in stmt:
            loop = stmt["for"]
            if loop.get("continuation") is not None or needs_loop(loop["statements"]):
                return True
        if "conditional" in stmt:
            c = stmt["conditional"]
            if any(
                needs_loop(b["statements"]) for b in [*c["branches"], c["fallback"]]
            ):
                return True
    return False


class Procedure:
    def __init__(self, graph, k, name):
        self.g, self.k, self.prefix = graph, k, name
        fn = graph.data["functions"][k]
        self.cg = ca.CodeGenerator(name + "steps.c")
        self.fn = fn
        self.ws = [2, 2, 1, 1]
        self.env, self.offsets, self.count, self.lines = {}, {}, 0, []
        symbols = []
        self.shapes = {}
        offset = 0
        for tag, fields in (
            ("p", fn["parameters"]),
            ("v", fn["outputs"] + fn["locals"]),
        ):
            for j, declaration in enumerate(fields):
                dims = shape(graph, declaration)
                length = width(dims)
                if length == 0 or offset + length > 1024:
                    raise Unsupported("procedure local size")
                slots = [
                    ca.SX.sym("slot" + str(i)) for i in range(offset, offset + length)
                ]
                self.env[tag, k, j] = unpack(dims, iter(slots))
                symbols.extend(slots)
                if tag == "v":
                    self.offsets[j] = offset
                    self.shapes[j] = dims
                offset += length
            if tag == "p":
                self.n = offset
        self.m = sum(width(self.shapes[i]) for i in range(len(fn["outputs"])))
        self.slots = offset
        self.v = vec(symbols)
        self.dv = ca.SX.sym("direction", offset)
        self.emit = self.lines.append

    def expression(self, ids, env, targets=None):
        self.count += 1
        if self.count > 512:
            raise Unsupported("too many procedure expressions")
        frame = env.copy()
        vals = [self.g.expr(j, frame) for j in ids]
        forms = [self.shapes[t] for t in targets] if targets is not None else [()]
        val = vec(
            [s for x, form in zip(vals, forms, strict=True) for s in flatten(x, form)]
        )
        if targets is None and not val.is_scalar():
            raise Unsupported("procedure condition shape")
        name = self.prefix + "expr" + str(self.count)

        # Control predicates are discrete, so they carry no tangent.
        def evaluator(label, exprs):
            fun = ca.Function(label, [self.v, self.dv], exprs, {"cse": True})
            self.ws[:] = map(
                max, self.ws, [fun.sz_arg(), fun.sz_res(), fun.sz_iw(), fun.sz_w()]
            )
            if sum(self.ws) > 32768:
                raise Unsupported("procedure workspace too large")
            self.cg.add(fun)
            return label + "(args,results,iw,work,0)"

        # Separate the derivative path so normal simulation never calls a
        # user-supplied derivative or finite-difference approximation.
        primal = evaluator(name, [ca.densify(val)])
        if targets is not None:
            tangent = evaluator(
                name + "ad",
                [ca.densify(val), ca.densify(ca.jtimes(val, self.v, self.dv))],
            )
            self.emit(f"if(seed<0 ? {primal} : {tangent}) return 0;")
        else:
            self.emit(f"if({primal}) return 0;")
        if targets is None:
            self.emit("if(!isfinite(tmp[0])) return 0;")
            return
        # Commit all tuple elements only after computing all old-value RHSs.
        j = 0
        if len(targets) != len(set(targets)):
            raise Unsupported("duplicate procedure write")
        for t in targets:
            for dest in range(self.offsets[t], self.offsets[t] + width(self.shapes[t])):
                self.emit(
                    f"if(!isfinite(tmp[{j}])) return 0; v[{dest}]=tmp[{j}]; if(seed>=0) d[{dest}]=dt[{j}];"
                )
                j += 1

    def conditional(self, cond, env, j=0):
        if j == len(cond["conditions"]):
            self.block(cond["fallback"]["statements"], env)
            return
        self.expression([cond["conditions"][j]], env)
        self.emit("if(tmp[0]!=0) {")
        self.block(cond["branches"][j]["statements"], env)
        self.emit("} else {")
        self.conditional(cond, env, j + 1)
        self.emit("}")

    def block(self, statements, env):
        for stmt in statements:
            self.g.charge()
            op, s = next(iter(stmt.items()))
            if op in ("assignment", "assignment_group"):
                group = [s] if op == "assignment" else s["assignments"]
                self.expression(
                    [a["rhs"] for a in group], env, [a["target"] for a in group]
                )
            elif op == "conditional":
                self.conditional(s, env)
            elif op == "assertion":
                if s.get("level") != "error":
                    raise Unsupported("non-error procedure assertion")
                self.expression([s["condition"]], env)
                self.emit("if(tmp[0]==0) return 0;")
            elif op == "require_assigned":
                t = s["target"]
                for idx in range(
                    self.offsets[t], self.offsets[t] + width(self.shapes[t])
                ):
                    self.emit(f"if(!isfinite(v[{idx}])) return 0;")
            elif op == "for":
                continuation = s.get("continuation")
                if continuation is None:
                    for frame in self.g.domains(s["domain"], env):
                        self.block(s["statements"], frame)
                else:
                    bs = self.g.data["domains"][s["domain"]]["domain"]["binders"]
                    if (
                        len(bs) != 1
                        or bs[0].get("provenance") != "Generated"
                        or not bs[0]["display_name"].startswith("__rumoca_while_")
                    ):
                        # The continuation of a finite for loop may still
                        # hold at the final iteration. Only break early.
                        self.emit("do {")
                        for frame in self.g.domains(s["domain"], env):
                            self.expression([continuation], frame)
                            self.emit("if(tmp[0]==0) break;")
                            self.block(s["statements"], frame)
                        self.emit("} while(0);")
                        continue
                    b = bs[0]
                    if (
                        b["lower"] != 1
                        or b["step"] != 1
                        or not 0 < b["upper"] <= 1000000
                    ):
                        raise Unsupported("unsupported while range")
                    self.emit(f"for(int trip=0;trip<{b['upper']};++trip) {{")
                    self.expression([continuation], env)
                    self.emit("if(tmp[0]==0) break; if(!budget--) return 0;")
                    self.block(s["statements"], env)
                    self.emit("}")
                    self.expression([continuation], env)
                    self.emit("if(tmp[0]!=0) return 0;")
            else:
                raise Unsupported("procedure statement " + op)

    def generate(self, folder):
        self.block(self.fn["statements"], self.env)
        source = self.cg.generate(str(folder) + "/")
        c = Path(source).read_text()
        return (
            c
            + f"""
static int ff_eval(const double *x,int seed,double *out) {{
    double v[{self.slots}],d[{self.slots}]={{0}},tmp[{self.slots}],dt[{self.slots}];
    const double *args[{self.ws[0]}]={{v,d}};
    double *results[{self.ws[1]}]={{tmp,dt}},work[{self.ws[3]}];
    casadi_int iw[{self.ws[2]}];
    int budget=1000000;
    for(int i=0;i<{self.slots};i++) v[i]=i<{self.n}?x[i]:NAN;
    if(seed>=0) d[seed]=1;
    {chr(10).join(self.lines)}
    for(int i=0;i<{self.m};i++) {{
        if(!isfinite(v[i+{self.n}])) return 0;
        out[i]=seed<0?v[i+{self.n}]:d[i+{self.n}];
    }}
    return 1;
}}
"""
        )
