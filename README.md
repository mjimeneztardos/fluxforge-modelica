# FluxForge 0.6.0

Experimental Modelica compiler backend for equation reduction and FMI 2.0 Model Exchange and Co-Simulation. FluxForge uses Rumoca for Modelica elaboration and CasADi for symbolic operations and C generation. It is not affiliated with OpenModelica or the Modelica Association.

**Engineering preview, not production-ready.** General initialization, dynamic state selection, triggered clocks and external functions remain incomplete.

## What we're building

FluxForge is an experimental path from Modelica equations to portable, testable simulation units:

1. **Elaborate** Modelica source with Rumoca to get a flat system of differential and algebraic equations.
2. **Reduce** that system in FluxForge to identify independent states and simplify the equations the solver must evaluate.
3. **Generate and export** C with CasADi and package an FMI 2.0 FMU. Model Exchange lets the host integrate the model; Co-Simulation uses FluxForge's internal integrator.
4. **Validate** the generated model against independent reference trajectories and check that saving and restoring simulation state reproduces the same result.

The near-term goal is reliable equation reduction and clear diagnostics when an example is unsupported. We measure progress by reproducible models and numerical checks, not just by whether an FMU builds.

## Run the two-rate controller

From the repository root, with Python and a native C compiler installed:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
mkdir -p build
python -m fluxforge build examples/clocked/SampledDrive.mo --interface both --max-step 0.0001 -o build/SampledDrive.fmu
python tools/clock_validation.py build/SampledDrive.fmu
```

The example samples shaft speed every 10 ms and updates torque every 30 ms. The included validation script compares both FMI modes against the closed-form shaft solution between ticks and checks Co-Simulation state rollback. Use only trusted models and FMUs: native compilation and simulation can execute code.

## Prior validation

The original 0.6.0 engineering run used a pinned matrix of 1,159 positive experiments (not all Modelica models). It built 566 FMUs; 468 agreed between FMI modes, 286 also matched an independent reference, and 79 matched all exported signals without translation warnings. Some table experiments used an adapter. Those historical results are not a fresh result for this source-only release; the full matrix, traces and binary artifacts are not included. No performance advantage over Dymola is established.

## Contributing

Contributors are welcome. See the [good first issues](https://github.com/mjimeneztardos/fluxforge-modelica/labels/good%20first%20issue), or open an issue before starting a larger change.

1. Fork the repo if you don't have write access. Clone your fork (or this repo if you do), create a branch from `main`, and install with `python -m pip install .` inside a Python 3.12 virtual environment. You'll also need a C compiler.
2. Keep the change focused. For a compiler bug, include the smallest redistributable `.mo` model that reproduces it, the command you ran, and expected versus actual behaviour. Don't include employer code, private models, credentials, or proprietary reference data.
3. Run the two-rate controller commands above. Include any targeted test and the numerical tolerance or expected failure in your PR. [GitHub Actions](https://github.com/mjimeneztardos/fluxforge-modelica/actions/workflows/sampled-drive.yml) runs the SampledDrive check for pull requests into `main`.
4. Open a PR into `main` with the problem, your change, and what you verified. Good first contributions include a small regression case, a clearer diagnostic, or a documentation fix. Contributions should be compatible with the project's Apache 2.0 licence.

## Third-party code

The included FMI 2 headers retain their original upstream legal notices. Rumoca and CasADi are installed separately; their own licences apply. No Modelica Standard Library or generated FMUs are vendored here.

## License

FluxForge code is released under the [Apache License 2.0](LICENSE). The vendored FMI 2 headers retain the licensing and notices found in their source files.
