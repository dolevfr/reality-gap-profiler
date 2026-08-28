# VLA implementation guide

## What is implemented

The project exposes a genuine closed observation/action loop for checkpoints trained by Qualia or LeRobot. At policy frequency, MuJoCo renders two RGB observations:

- `observation.images.scene`: fixed external camera, `uint8[H,W,3]`
- `observation.images.wrist`: tool-mounted camera, `uint8[H,W,3]`
- `observation.state`: `[x, y, z, grip]`, `float32[4]`
- `task`: natural-language instruction

The policy returns the common absolute Cartesian action:

```text
action = [x_target, y_target, z_target, grip_target]
```

The pick-place adapter duplicates the gripper target for its two finger actuators. The peg adapter ignores the gripper coordinate while retaining the same dataset shape. Actuator controls are clipped to the limits compiled into the MuJoCo model.

Object pose, target pose, contacts, failure labels, and simulation parameters are never included in policy observations. They remain available only to the evaluator after actions have been executed.

## Language grounding

The language scenario always presents two cubes and two bins. Its four tasks are balanced during generation:

1. orange cube → green bin
2. orange cube → blue bin
3. blue cube → green bin
4. blue cube → blue bin

For the same seed, changing the task leaves the initial images and robot state identical. Only the instruction and expert actions change. A test enforces this counterfactual property so the model cannot infer the selected object from its initial pose.

## Demonstration semantics

The classical policies act as deterministic substitutes for human teleoperation. Learned policies never call them.

Demonstration experts use ground-truth task geometry to provide clean labels. Camera extrinsic errors still change the camera pixels, but do not cause the demonstrator to aim at a false location. This mirrors a human operator correcting from what they see instead of copying a broken production controller.

Every accepted episode must pass the scenario's success evaluator. Failed expert attempts are excluded and recorded as extra generation attempts in `generation_manifest.json`.

## Dataset profiles

- `nominal`: clean demonstrations around the calibrated workcell.
- `broad`: mass, friction, object scale, actuator strength, camera pose and other parameters are spread over wide ranges.
- `targeted`: extra density around camera-X shifts and low-gripper-friction cases that the original profiler identified as important.

Each output is a real LeRobotDataset v3 containing Parquet trajectory data, camera videos or images, task metadata, dataset statistics, and a generation manifest. The tests reopen the completed dataset through `LeRobotDataset` and decode its tensors.

## Qualia training handoff

1. Generate the dataset with a Hugging Face-style repository ID from the beginning.
2. Authenticate with Hugging Face and publish the dataset using LeRobot's `push_to_hub()` method or the Hugging Face CLI.
3. In Qualia, create a SmolVLA fine-tuning job.
4. Select the generated LeRobotDataset v3 repository.
5. Map the scene and wrist image keys exactly as shown in `configs/vla_training.yaml`.
6. Train the nominal, broad and targeted datasets as separate checkpoints with identical hyperparameters.
7. Copy each completed model repository ID into `reality-gap vla-rollout` or `vla-eval`.

The machine used to build this project does not expose a working CUDA device. Dataset generation and deterministic evaluation plumbing run locally; model fine-tuning belongs on Qualia's cloud GPU, and checkpoint inference can run on CPU without real-time guarantees.

## Closed-loop evaluation

At 10 Hz, the executor captures new pixels and state, asks the checkpoint for an action, executes it through MuJoCo, and observes the resulting scene again. SmolVLA's internal action queue can therefore provide action chunks while the environment remains closed-loop.

The robustness suite includes:

- 12 mm camera translation
- 10° camera yaw
- low gripper friction
- 120 ms actuation latency
- Gaussian image noise
- partial visual occlusion
- dim and blurred images

The report contains episode records, per-condition success rates, inference latency, videos, and a comparison chart. The intended ablation is nominal data versus broad domain randomization versus failure-targeted data.

## Honest boundary

This repository does not claim that a trained VLA already succeeds. A real checkpoint must be produced by the external training job. What is complete is the reproducible interface around that job: data generation, schema validation, model loading, closed-loop control, failure measurement, perturbation testing, and the improvement experiment.
