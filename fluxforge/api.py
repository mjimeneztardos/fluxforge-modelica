"""Batch API. Use a single Compiler per worker to amortize library loading."""

from dataclasses import dataclass
from pathlib import Path

import rumoca

from .emit import build, export_symbolic, jacobian
from .hybrid import graph_for
from .frontend import Graph, Unsupported
from .reduce import Program, lower, select_outputs


@dataclass
class Translation:
    name: str
    graph: Graph
    program: Program

    @property
    def statistics(self):
        return self.program.stats

    def initial_jacobian(self):
        return jacobian(self.program)

    def export(self, directory):
        export_symbolic(self.program, self.graph, directory)

    def fmu(self, path, max_step=0.001, **kwargs):
        return build(self.program, self.name, path, step=max_step, **kwargs)


class Compiler:
    """Rust elaborator and hybrid DAE backend. Inputs must be trusted."""

    def __init__(self, msl=None, libraries=(), *, external_dir=None, allow_fd=False):
        self.external_dir = str(Path(external_dir).resolve()) if external_dir else None
        self.allow_fd = allow_fd
        self.msl = str(Path(msl).resolve()) if msl else None
        roots = [str(Path(lib).resolve()) for lib in libraries]
        if msl:
            roots.extend(
                str(Path(msl).resolve() / p)
                for p in ("Modelica", "Complex.mo", "ModelicaServices")
            )
        self.session = rumoca.Session(roots=roots)

    def translate(self, source, model=None, parameters=None, observe=None):
        path = Path(source).resolve()
        name = model or path.stem
        m = self.session.load(path, model=name)
        if parameters:
            m = m.with_params(recompile=True, **parameters)
        data = m.to_dict("dae")
        if data["schema_version"] != 59:
            raise Unsupported("incompatible DAE schema")
        data["storage"]["ff_msl"] = self.msl
        data["storage"].update(
            ff_external_dir=self.external_dir, ff_allow_fd=self.allow_fd
        )
        g = graph_for(data["storage"])
        return Translation(name, g, select_outputs(lower(g), observe))
