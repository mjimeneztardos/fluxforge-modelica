"""Independent host for validation and analysis of FluxForge FMUs using FMPy."""

import ctypes as ct
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np


@contextmanager
def instance(path, interface="cs", start_time=0.0):
    from fmpy import extract, read_model_description
    from fmpy.fmi2 import FMU2Slave, FMU2Model
    from fmpy.validation import validate_fmu

    path = str(Path(path).resolve())
    errors = validate_fmu(path)
    if errors:
        raise ValueError("FMI validation: " + repr(errors[:3]))
    md = read_model_description(path)
    refs = {v.name: v.valueReference for v in md.modelVariables}
    with tempfile.TemporaryDirectory() as tmp:
        extract(path, tmp)
        if interface not in ("me", "cs"):
            raise ValueError("interface must be me or cs")
        kind = md.modelExchange if interface == "me" else md.coSimulation
        if not kind:
            raise ValueError("requested interface unavailable")
        cls = FMU2Model if interface == "me" else FMU2Slave
        m = cls(
            guid=md.guid,
            unzipDirectory=tmp,
            modelIdentifier=kind.modelIdentifier,
            instanceName="flux",
        )
        m.ff_types = {v.valueReference: v.type for v in md.modelVariables}
        m.instantiate()
        try:
            m.setupExperiment(startTime=float(start_time))
            m.enterInitializationMode()
            m.exitInitializationMode()
            if interface == "me":
                more, stop, *_ = m.newDiscreteStates()
                if more or stop:
                    raise RuntimeError("unexpected event iteration")
                m.enterContinuousTimeMode()
            audit = m.dll.ffMaxResidual
            audit.restype = ct.c_double
            audit.argtypes = [ct.c_void_p]
            yield m, refs, lambda: audit(m.component)
        finally:
            m.freeInstance()


def read_values(m, ids):
    """Use each variable's declared FMI getter and preserve caller order."""
    groups = {}
    for i, vr in enumerate(ids):
        kind = m.ff_types[vr]
        groups.setdefault("Integer" if kind == "Enumeration" else kind, []).append(
            (i, vr)
        )
    data = [None] * len(ids)
    for kind, items in groups.items():
        indices, vrs = zip(*items)
        values = getattr(m, "get" + kind)(list(vrs))
        for i, value in zip(indices, values, strict=True):
            data[i] = value
    return data


def sample(path, ts, keys=None):
    with instance(path) as (m, refs, audit):
        ids = [refs[k] for k in keys] if keys is not None else list(refs.values())
        data = []
        now = 0.0
        for t in ts:
            if t < now:
                raise ValueError("nonmonotone time")
            if t > now:
                m.doStep(now, t - now)
            data.append([t] + read_values(m, ids) + [audit()])
            now = t
        m.terminate()
        return ["time"] + (list(keys) if keys is not None else list(refs)) + [
            "max_abs_residual"
        ], np.array(data)
