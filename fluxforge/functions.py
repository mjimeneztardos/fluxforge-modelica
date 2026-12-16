"""Specialize pure schema-59 functions into the caller's symbolic graph."""

from dataclasses import dataclass
from .errors import Unsupported


@dataclass(frozen=True)
class Record:
    type_id: int
    members: tuple


class DynamicAssertion(Unsupported):
    pass


class FunctionCompiler:
    def call(self, spec, parent):
        k, owner = spec["function"], spec["owner"]
        fn = self.data["functions"][k]
        name = fn["name"]
        if name.startswith("Modelica.Blocks.Tables.Internal.get") and any(
            t in name for t in ("Value", "Abscissa", "TimeTableTmin", "TimeTableTmax")
        ):
            from .table_ir import lookup

            return lookup(self, spec, parent, name)
        if spec.get("derivative") is not None:
            raise Unsupported("higher derivative function " + name)
        if fn.get("external") and not self.data.get("ff_external_dir"):
            raise Unsupported("external C requires a trusted --external-dir: " + name)
        if not fn.get("external") and not fn["statements"]:
            raise Unsupported("empty function " + name)
        cache = parent if parent else self.static
        key = ("call", owner, k)
        if key not in cache:
            args = [self.expr(t, parent) for t in self.args[owner]]
            if len(args) != len(fn["parameters"]):
                raise Unsupported("function arity " + name)
            if k in self.calls or len(self.calls) >= 40:
                raise Unsupported("recursive or deep function " + name)
            self.calls.append(k)
            try:
                from .procedures import needs_loop
                from .native_calls import compile_call

                if (
                    fn.get("external")
                    or needs_loop(fn["statements"])
                    or k in self.native_calls
                ):
                    cache[key] = compile_call(self, k, args)
                    return cache[key][spec["output"]]
                frame = {("p", k, i): v for i, v in enumerate(args)}
                try:
                    self.execute(fn["statements"], k, frame)
                except DynamicAssertion:
                    cache[key] = compile_call(self, k, args)
                    return cache[key][spec["output"]]
                try:
                    cache[key] = tuple(
                        frame["v", k, i] for i in range(len(fn["outputs"]))
                    )
                except KeyError:
                    raise Unsupported("unassigned function output " + name) from None
            finally:
                self.calls.pop()
        return cache[key][spec["output"]]

    def execute(self, stmts, k, frame):
        for stmt in stmts:
            self.charge()
            op, x = next(iter(stmt.items()))
            if op == "for":
                for ctx in self.domains(x["domain"], frame):
                    self.execute(x["statements"], k, ctx)
                    for slot in x["targets"]:
                        frame["v", k, slot] = ctx["v", k, slot]
            elif op == "conditional":
                branches = []
                fallback = x["fallback"]
                for predicate, block in zip(
                    x["conditions"], x["branches"], strict=True
                ):
                    condition = self.expr(predicate, frame.copy())
                    if not condition.is_scalar():
                        raise Unsupported("function condition shape")
                    if condition.is_constant():
                        if bool(condition):
                            fallback = block
                            break
                        continue
                    branch = frame.copy()
                    self.execute(block["statements"], k, branch)
                    branches.append((condition, branch))
                result = frame.copy()
                self.execute(fallback["statements"], k, result)
                for test, branch in reversed(branches):
                    joint = {}
                    for key in branch.keys() & result.keys():
                        a, b = branch[key], result[key]
                        joint[key] = a if a is b else self.select(test, a, b)
                    result = joint
                frame.clear()
                frame.update(result)
            elif op == "require_assigned":
                if ("v", k, x["target"]) not in frame:
                    raise Unsupported("incomplete function initialization")
            elif op == "assertion":
                test = self.expr(x["condition"], frame.copy())
                if not test.is_constant():
                    raise DynamicAssertion("runtime assertion")
                if not bool(test):
                    raise Unsupported(
                        "unproven function assertion "
                        + self.data["functions"][k]["name"]
                    )
            elif op in ("assignment", "assignment_group"):
                assignments = [x] if op == "assignment" else x["assignments"]
                # Evaluate the entire tuple in the pre-assignment environment.
                # Memoized expression nodes never survive a write or iteration.
                memo = frame.copy()
                updates = {
                    ("v", k, a["target"]): self.expr(a["rhs"], memo)
                    for a in assignments
                }
                if len(updates) != len(assignments):
                    raise Unsupported("conflicting function assignment")
                frame.update(updates)
            else:
                raise Unsupported(
                    "function statement "
                    + op
                    + " in "
                    + self.data["functions"][k]["name"]
                )
