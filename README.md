<div align="center">

# Reality Gap Profiler

**A rendered MuJoCo benchmark that identifies which simulation parameters are most likely to cause real-world manipulation failures.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![MuJoCo](https://img.shields.io/badge/simulator-MuJoCo-00A6D6)](https://mujoco.org/)
[![Tests](https://img.shields.io/badge/tests-25%20passing-2ea44f)](#tests)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

![Rendered pick-and-place rollout](docs/media/demo.gif)

[Watch the full-quality MP4](docs/media/demo.mp4)

</div>

## The question

Sim-to-real work often begins with broad domain randomization. This project asks a more operational question:

> For this task and policy, which mismatches between simulation and the physical workcell actually deserve calibration effort?

The profiler runs visible manipulation workcells, labels task-specific failure modes, and exposes a common scenario interface for studying which simulation parameters actually affect success. The pick-and-place benchmark also samples physical and deployment parameters using a Latin-hypercube design, ranks each parameter's predictive effect, and turns the result into a calibration checklist and browser-ready report.

## Scenarios

### Pick-and-place

A Cartesian manipulator grasps a randomized object and transfers it into a target fixture. The profiler diagnoses perception misses, failed grasps, slips, placement errors, and unstable placements.

### Peg-in-hole

A classical smooth align–approach–insert controller performs a contact-rich precision task. The left rollout is nominal; the right rollout has a 6 mm perception bias and jams at the fixture rim.

![Nominal and jammed peg-in-hole rollouts](docs/media/peg_in_hole.gif)

[Nominal insertion MP4](docs/media/peg_in_hole_success.mp4) · [Jammed insertion MP4](docs/media/peg_in_hole_jammed.mp4)

The scenario measures insertion depth, alignment error, peak contact force, first-contact time, and accumulated contact count. Its failure taxonomy distinguishes `alignment_miss`, `jammed`, `partial_insertion`, `excessive_force`, and `success`.

## What it models

| Gap family | Parameters |
|---|---|
| Physics | Object mass, object/table friction, gripper friction, object size |
| Perception | Camera yaw and XY extrinsic offsets |
| Control | Actuator strength and observation-to-action latency |
| Insertion | Peg mass/tilt, hole clearance, contact friction and fixture offset |

Each rollout records the sampled parameters, success, placement error, maximum lift height, contact timing, slip detection, and a ground-truth failure label such as `perception_miss`, `grasp_failed`, or `placement_miss`.

## Example result

The included 120-episode experiment achieved a deliberately challenging **31.7% success rate** across the randomized operating envelope. A held-out classifier reached approximately **0.80 ROC AUC**. Camera X calibration was the strongest predictor of failure, followed by gripper friction.

![Ranked reality-gap importance](docs/media/parameter_importance.png)

The joint success surface makes the engineering tradeoff visible: accurate camera calibration cannot compensate for every contact condition, and high friction cannot rescue a sufficiently biased grasp.

![Success heatmap](docs/media/success_heatmap.png)

These importances are diagnostic rather than automatically causal. The generated checklist recommends controlled physical measurements or interventions before changing a production cell.

## Pipeline

```text
Latin-hypercube scenario generator
                │
                ▼
     MuJoCo manipulation rollout ─────► annotated MP4 replay
                │
                ▼
       structured rollout records
                │
                ▼
 random-forest + permutation analysis
                │
                ├────────► sensitivity plots
                └────────► minimum calibration checklist + HTML report
```

The numerical sweep is headless for speed. Only selected successes and failures are deterministically replayed through MuJoCo's renderer.

## Quick start

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install -e .

# Render one nominal episode
.venv/bin/reality-gap demo --output artifacts/nominal.mp4

# Render the nominal peg-in-hole scenario
.venv/bin/reality-gap demo \
  --scenario peg-in-hole \
  --output artifacts/peg-success.mp4

# Reproduce a calibrated insertion failure
.venv/bin/reality-gap demo \
  --scenario peg-in-hole \
  --perception-offset-x-mm 6 \
  --output artifacts/peg-jammed.mp4

# Render an obvious camera-calibration failure
.venv/bin/reality-gap demo \
  --camera-yaw 18 \
  --output artifacts/camera-failure.mp4

# Run the complete benchmark and generate artifacts/run/report.html
.venv/bin/reality-gap sweep \
  --episodes 120 \
  --output-dir artifacts/run
```

EGL is selected automatically, so rendering works on a headless CPU-only Linux machine as well as an NVIDIA system. A 24-episode sweep is useful for a quick smoke run.

## Outputs

```text
artifacts/run/
├── report.html                  # Main portfolio dashboard
├── rollouts.csv                 # Reproducible episode-level data
├── parameter_importance.csv
├── calibration_checklist.txt
├── summary.json
├── plots/
└── videos/
```

Pick-and-place sampling bounds live in [`configs/default.yaml`](configs/default.yaml); peg geometry and controller defaults live in [`configs/peg_in_hole.yaml`](configs/peg_in_hole.yaml).

## Scenario interface

Every task implements the same lifecycle:

```python
class Scenario:
    def build_mjcf(parameters): ...
    def initialize(model, data, parameters, rng, control_dt): ...
    def after_substep(model, data, runtime, time_s): ...
    def after_control_step(model, data, runtime, time_s): ...
    def overlay_lines(model, data, runtime, parameters, episode_id, time_s, stage): ...
    def evaluate(model, data, runtime, parameters): ...
```

The shared engine owns stepping, deterministic seeds, action application, rendering, MP4 encoding, and result serialization. Scenarios own their MJCF, controller, task state, diagnostic overlay, metrics, and failure semantics. New workcells can therefore be added without duplicating simulation infrastructure.

## Tests

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q
```

The 25-test suite covers:

- MJCF compilation and parameterized physics
- Camera-extrinsic and action-latency semantics
- Deterministic simulation and nominal task success
- Expected perception failures
- Headless rendering and playable MP4 generation
- Latin-hypercube reproducibility
- Feature exclusion and importance ranking
- Plot, checklist, and HTML report generation
- Scenario registration and generic-engine compatibility
- Peg MJCF/configuration validation
- Nominal insertion, calibration-induced jams, and tilt failures
- End-to-end peg CLI rendering

## Design notes

Both workcells use compact Cartesian manipulators rather than heavyweight mesh assets. This keeps thousands of contact-rich rollouts fast and deterministic on a laptop while preserving the variables under investigation. Each controller follows smooth time-parameterized stages so initialization transients are not mistaken for meaningful reality gaps.

## License

[MIT](LICENSE)
