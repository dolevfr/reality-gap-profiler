<div align="center">

# Reality Gap Profiler

**Find the reality gaps that break a robot, then use them to harden its vision-language-action policy.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![MuJoCo](https://img.shields.io/badge/simulator-MuJoCo-00A6D6)](https://mujoco.org/)
[![Tests](https://img.shields.io/badge/tests-36%20passing-2ea44f)](#tests)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

![A pixel-language-action policy failing before profiler-guided calibration and succeeding after it](docs/media/vla_profiler_before_after.gif)

[Full-quality side-by-side MP4](docs/media/vla_profiler_before_after.mp4) · [failure alone](docs/media/vla_without_profiler.mp4) · [success alone](docs/media/vla_with_profiler.mp4)

</div>

## The project in 30 seconds

Simulation-to-real deployment often starts by randomizing everything. This project asks a more useful question:

> For this task and policy, which mismatches between simulation and the physical workcell actually deserve calibration effort?

The profiler runs hundreds of randomized MuJoCo rollouts, labels concrete failure modes, and ranks the parameters that predict failure. Those rankings are then actionable: calibrate the important quantity or concentrate new demonstrations around it, retrain, and evaluate on the same held-out gap.

The animation above is an actual closed-loop run of that before/after cycle:

1. The nominal-only pixel-language-action policy works when the simulated camera is perfectly calibrated.
2. A held-out **+25 mm scene-camera shift** moves the visual evidence and causes a failed grasp.
3. The profiler identifies camera X as a high-impact gap.
4. A profiler-targeted version learns from camera-shift examples and workcell-relative visual anchors, then succeeds on the same task, seed, physics, instruction and camera shift.

| Same +25 mm test episode | Training/calibration evidence | Outcome | Placement error |
|---|---|---:|---:|
| Without profiler | 32 nominal rendered samples | `grasp_failed` | 418.7 mm |
| With profiler | 72 targeted samples spanning ±30 mm | `success` | 2.9 mm |

This local comparison uses a deliberately small learned diagnostic policy: RGB color features select the language-requested cube, a learned projection estimates its workspace position, and the policy emits canonical robot actions. It receives no simulator object coordinates. It is reproducible on this laptop and exercises the same observation/action loop as a foundation-model checkpoint, but it is **not** presented as SmolVLA.

## Measured before/after result

Both policy variants were evaluated closed-loop on all four language tasks at five held-out camera shifts. The nominal-only version succeeded in **10/20 episodes (50%)**; the profiler-targeted version succeeded in **20/20 (100%)**. Each bar contains four episodes—one per object/destination instruction—and every episode is recorded in the linked CSV.

![Closed-loop success of nominal-only and profiler-targeted pixel-language-action policies](docs/media/vla_profiler_ablation.png)

[Raw 40-episode ablation table](docs/media/vla_profiler_ablation.csv) · [Saved learned calibration weights](docs/media/pixel_language_calibrators.json) · [Reproduction script](scripts/generate_readme_media.py)

This is an intervention study, not a claim that permutation importance is automatically causal. The profiler selected the camera-shift hypothesis; held-out episodes test whether the targeted response actually fixes it.

## What we see versus what the robot sees

![External observer, fixed scene camera, and tool-mounted wrist camera views of the same MuJoCo state](docs/media/vla_three_perspectives.png)

The external view exists only for human inspection and portfolio videos. The policy input contains the fixed `scene` RGB image, the moving `wrist` RGB image, four-dimensional robot state, and the language instruction. Object and target ground-truth coordinates are deliberately excluded.

```text
scene RGB + wrist RGB + [x, y, z, grip] + instruction
                         ↓
                    VLA policy
                         ↓
              action [x, y, z, grip]
                         ↓
                MuJoCo → new images
```

## Scenarios

### Pick-and-place

A Cartesian manipulator grasps a randomized object and transfers it into a target fixture. The profiler diagnoses perception misses, failed grasps, slips, placement errors, and unstable placements.

### Peg-in-hole

A classical smooth align–approach–insert controller performs a contact-rich precision task. The left rollout is nominal; the right rollout has a 6 mm perception bias and jams at the fixture rim.

![Nominal and jammed peg-in-hole rollouts](docs/media/peg_in_hole.gif)

[Nominal insertion MP4](docs/media/peg_in_hole_success.mp4) · [Jammed insertion MP4](docs/media/peg_in_hole_jammed.mp4)

The scenario measures insertion depth, alignment error, peak contact force, first-contact time, and accumulated contact count. Its failure taxonomy distinguishes `alignment_miss`, `jammed`, `partial_insertion`, `excessive_force`, and `success`.

### Language-conditioned VLA workcell

The VLA scenario contains orange and blue cubes plus green and blue bins. The same rendered scene supports four counterfactual instructions, such as “Pick up the blue cube and place it in the green bin.” Changing only the language must change which object is picked and where it is placed. Both manipulation tasks share the canonical action `[x, y, z, grip]`.

The repository provides two policy levels:

- `PixelLanguageActionPolicy` is the lightweight learned diagnostic baseline used for the fully local, visible before/after experiment above.
- `LeRobotVLAPolicy` loads real SmolVLA/π checkpoints trained by Qualia or LeRobot and executes them through the same closed-loop simulator.

The repository now implements the complete local side of a VLA workflow:

```text
MuJoCo expert demonstrations
        ↓  two RGB cameras + state + language + action
LeRobotDataset v3
        ↓
SmolVLA fine-tuning on Qualia/cloud GPU
        ↓
closed-loop checkpoint inference in MuJoCo
        ↓
held-out reality-gap evaluation and targeted-data retraining
```

![Scene and wrist observations in the closed-loop policy executor](docs/media/vla_observation_loop.gif)

[Full-quality policy-observation MP4](docs/media/vla_observation_loop.mp4) — shown with the deterministic expert-action replay used to test the closed-loop executor; it is not presented as a trained checkpoint.

No foundation-model checkpoint is committed: SmolVLA fine-tuning requires a Hugging Face/Qualia account and a GPU job. The README therefore separates measured local diagnostic-policy results from the future SmolVLA ablation. The simulator, standards-compliant dataset exporter, checkpoint adapter, closed-loop executor, perturbation suite, and report generator are implemented and tested.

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

# Render a language-selected expert demonstration
.venv/bin/reality-gap demo \
  --scenario language-pick-place \
  --object-color blue \
  --target-color green \
  --output artifacts/language-pick-place.mp4

# Render an obvious camera-calibration failure
.venv/bin/reality-gap demo \
  --camera-yaw 18 \
  --output artifacts/camera-failure.mp4

# Run the complete benchmark and generate artifacts/run/report.html
.venv/bin/reality-gap sweep \
  --episodes 120 \
  --output-dir artifacts/run

# Reproduce every VLA camera view, before/after video and local ablation plot
MPLCONFIGDIR=/tmp/reality_gap_mpl MUJOCO_GL=egl \
  .venv/bin/python scripts/generate_readme_media.py
```

## VLA workflow

Install the optional LeRobot runtime documented by Qualia:

```bash
.venv/bin/python -m pip install -e '.[vla]'
```

Generate a balanced two-camera LeRobotDataset v3 locally:

```bash
.venv/bin/reality-gap vla-data \
  --episodes 400 \
  --profile nominal \
  --repo-id YOUR_HF_USER/reality-gap-vla-nominal \
  --output-dir artifacts/vla/nominal
```

`--profile broad` spreads demonstrations across many physical and camera parameters. `--profile targeted` concentrates data around camera-X and low-friction conditions identified by the original profiler. Experts are oracle/teleoperation stand-ins: camera perturbations alter recorded pixels without corrupting demonstration targets.

Fine-tune `lerobot/smolvla_base` using [`configs/vla_training.yaml`](configs/vla_training.yaml) in Qualia, then run the resulting Hugging Face checkpoint closed-loop:

```bash
.venv/bin/reality-gap vla-rollout \
  --policy-path YOUR_HF_USER/reality-gap-smolvla \
  --dataset-root artifacts/vla/nominal \
  --dataset-repo-id YOUR_HF_USER/reality-gap-vla-nominal \
  --object-color blue \
  --target-color green \
  --output artifacts/vla/blue-to-green.mp4
```

Compare nominal, broad-randomization, and targeted-data checkpoints under camera shifts, latency, friction, noise, blur, and occlusion:

```bash
.venv/bin/reality-gap vla-eval \
  --policy nominal=YOUR_HF_USER/smolvla-nominal \
  --policy broad=YOUR_HF_USER/smolvla-broad \
  --policy targeted=YOUR_HF_USER/smolvla-targeted \
  --dataset-root artifacts/vla/nominal \
  --dataset-repo-id YOUR_HF_USER/reality-gap-vla-nominal
```

See [`docs/VLA_GUIDE.md`](docs/VLA_GUIDE.md) for the observation/action contract, Qualia handoff, evaluation design, and leakage controls.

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

The 36-test suite covers:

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
- Language counterfactuals with identical initial pixels
- Real scene/wrist policy camera observations
- Oracle-free observation and common action contracts
- Deterministic sensor perturbations
- Closed-loop VLA action execution
- Profiler-targeted recovery from a held-out 25 mm camera shift
- LeRobotDataset v3 generation and round-trip decoding
- Machine-readable and browser-ready VLA robustness reporting

## Design notes

Both workcells use compact Cartesian manipulators rather than heavyweight mesh assets. This keeps thousands of contact-rich rollouts fast and deterministic on a laptop while preserving the variables under investigation. Each controller follows smooth time-parameterized stages so initialization transients are not mistaken for meaningful reality gaps.

## License

[MIT](LICENSE)
