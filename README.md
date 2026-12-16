# FluxForge 0.6.0

Experimental Modelica compiler backend for equation reduction and FMI 2.0 Model Exchange and Co-Simulation. FluxForge uses Rumoca for Modelica elaboration and CasADi for symbolic operations and C generation. It is not affiliated with OpenModelica or the Modelica Association.

**Engineering preview, not production-ready.** General initialization, dynamic state selection, triggered clocks and external functions remain incomplete.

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

## Third-party code

The included FMI 2 headers retain their original upstream legal notices. Rumoca and CasADi are installed separately; their own licences apply. No Modelica Standard Library or generated FMUs are vendored here.

## License

FluxForge code is released under the [Apache License 2.0](LICENSE). The vendored FMI 2 headers retain the licensing and notices found in their source files.
