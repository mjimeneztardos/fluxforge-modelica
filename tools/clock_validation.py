"""Closed-form and state-rollback tests for the two-rate SampledDrive FMU."""

from pathlib import Path
import argparse
import hashlib
import json
import math
import numpy as np
from fmpy import simulate_fmu
from fmpy.validation import validate_fmu
from fluxforge.runner import instance

ROOT = Path(__file__).resolve().parents[1]
SIGNALS = ["speed", "measured", "torque"]


class ExactDrive:
    """Integrate the scalar ODE exactly with piecewise constant torque.

    Use integer microseconds for event times and the output grid. The
    measurement ticks every 10 ms and the torque ticks every 30 ms.
    """

    def __init__(self):
        self.now = self.next = 0
        self.speed = self.torque = self.measurement = 0.0

    def evolve(self, end):
        self.speed += (2 * self.torque - self.speed) * (
            -math.expm1(-0.5 * (end - self.now) * 1e-6)
        )
        self.now = end

    def at(self, end, request=10.0):
        if end < self.now:
            raise ValueError("reversed time")
        while self.next <= end:
            self.evolve(self.next)
            self.measurement = self.speed
            if self.next % 30000 == 0:
                self.torque = 0.4 * self.torque + 2 * (request - self.measurement)
            self.next += 10000
        self.evolve(end)
        return [self.speed, self.measurement, self.torque]


def regular(path, kind):
    data = simulate_fmu(
        str(path),
        fmi_type=kind,
        solver="CVode",
        relative_tolerance=1.0e-11,
        stop_time=1.2,
        output_interval=0.001,
        output=SIGNALS,
        record_events=False,
    )
    np.testing.assert_allclose(
        data["time"], np.arange(1201) * 0.001, atol=1.0e-12, rtol=0
    )
    oracle = ExactDrive()
    expected = np.array([oracle.at(i * 1000) for i in range(1201)])
    actual = np.column_stack([data[s] for s in SIGNALS])
    np.testing.assert_allclose(actual, expected, atol=2.0e-7, rtol=0)
    return {
        s: float(np.max(abs(actual[:, i] - expected[:, i])))
        for i, s in enumerate(SIGNALS)
    }


def variable(path):
    oracle = ExactDrive()
    oracle.at(0)
    rng = np.random.default_rng(6174)
    peak = 0.0
    with instance(path, "cs") as (m, vr, residual):
        ids = [vr[k] for k in SIGNALS]
        for j in range(120):
            start = oracle.now
            end = start + int(rng.integers(501, 97500))
            demand = float(rng.uniform(-12, 25))
            expected = oracle.at(end, demand)
            state = m.getFMUstate()

            def step(u):
                m.setReal([vr["request"]], [u])
                m.doStep(start * 1e-6, (end - start) * 1e-6)
                if not 0 <= residual() < 1e-9:
                    raise AssertionError("residual")
                return m.getReal(ids)

            try:
                first = step(demand)
                m.setFMUstate(state)
                step(demand + 3.0)
                m.setFMUstate(state)
                replay = step(demand)
                np.testing.assert_array_equal(first, replay)
                np.testing.assert_allclose(first, expected, atol=5e-10, rtol=0)
                peak = max(peak, float(np.max(np.abs(np.subtract(expected, first)))))
            finally:
                m.freeFMUstate(state)
        m.terminate()
    return {"variable_intervals": 120, "rollback_repeats": 120, "max_abs_error": peak}


def validate(path):
    issues = validate_fmu(str(path))
    if issues:
        raise ValueError(issues)
    return dict(
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        points_per_interface=1201,
        me_max_abs=regular(path, "ModelExchange"),
        cs_max_abs=regular(path, "CoSimulation"),
        **variable(path),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "unit", type=Path, nargs="?", default=ROOT / "fmus/SampledDrive-Dual.fmu"
    )
    print(json.dumps(validate(ap.parse_args().unit), indent=2))
