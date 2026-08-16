<div align="center">

# Reality Gap Profiler

**A rendered MuJoCo benchmark that identifies which simulation parameters are most likely to cause real-world manipulation failures.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![MuJoCo](https://img.shields.io/badge/simulator-MuJoCo-00A6D6)](https://mujoco.org/)
[![Tests](https://img.shields.io/badge/tests-18%20passing-2ea44f)](#tests)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

![Rendered pick-and-place rollout](docs/media/demo.gif)

[Watch the full-quality MP4](docs/media/demo.mp4)

</div>

## The question

Sim-to-real work often begins with broad domain randomization. This project asks a more operational question:

> For this task and policy, which mismatches between simulation and the physical workcell actually deserve calibration effort?

The profiler runs a visible pick-and-place workcell, samples physical and deployment parameters using a Latin-hypercube design, labels failure modes, and ranks each parameter's predictive effect on task success. It then turns the result into a calibration checklist and a browser-ready report.

## What it models

| Gap family | Parameters |
|---|---|
| Physics | Object mass, object/table friction, gripper friction, object size |
| Perception | Camera yaw and XY extrinsic offsets |
| Control | Actuator strength and observation-to-action latency |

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

All sampling bounds, seeds, timing values, and rendering settings live in [`configs/default.yaml`](configs/default.yaml).

## Tests

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q
```

The 18-test suite covers:

- MJCF compilation and parameterized physics
- Camera-extrinsic and action-latency semantics
- Deterministic simulation and nominal task success
- Expected perception failures
- Headless rendering and playable MP4 generation
- Latin-hypercube reproducibility
- Feature exclusion and importance ranking
- Plot, checklist, and HTML report generation

## Design notes

The workcell uses a compact Cartesian manipulator rather than a heavyweight mesh asset. This keeps thousands of contact-rich rollouts fast and deterministic on a laptop while preserving the variables under investigation. The controller follows smooth time-parameterized stages—approach, descend, grasp, lift, transfer, lower, and release—so initialization transients are not mistaken for meaningful reality gaps.

## License

[MIT](LICENSE)

