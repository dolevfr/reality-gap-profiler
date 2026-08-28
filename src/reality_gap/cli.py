from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys

import pandas as pd

from .analysis import analyze
from .config import GapParameters, load_config
from .reporting import generate_report
from .scenarios.language_pick_place import LanguagePickPlaceScenario, LanguagePickTask
from .scenarios.peg_in_hole import load_peg_config
from .simulation import run_episode, run_peg_episode, run_scenario_episode
from .sweep import run_sweep
from .vla.dataset import generate_lerobot_dataset


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="reality-gap", description="Profile task-specific reality gaps in rendered MuJoCo workcells.")
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="Render one episode")
    demo.add_argument("--scenario", choices=["pick-place", "language-pick-place", "peg-in-hole"], default="pick-place")
    demo.add_argument("--config")
    demo.add_argument("--output", default="artifacts/demo.mp4")
    demo.add_argument("--seed", type=int)
    demo.add_argument("--camera-yaw", type=float)
    demo.add_argument("--latency-ms", type=float)
    demo.add_argument("--gripper-friction", type=float)
    demo.add_argument("--clearance-mm", type=float)
    demo.add_argument("--perception-offset-x-mm", type=float)
    demo.add_argument("--perception-offset-y-mm", type=float)
    demo.add_argument("--peg-tilt-deg", type=float)
    demo.add_argument("--object-color", choices=["orange", "blue"], default="orange")
    demo.add_argument("--target-color", choices=["green", "blue"], default="green")

    sweep = sub.add_parser("sweep", help="Run randomized episodes and create a report")
    sweep.add_argument("--config", default="configs/default.yaml")
    sweep.add_argument("--output-dir", default="artifacts/run")
    sweep.add_argument("--episodes", type=int)
    sweep.add_argument("--no-render", action="store_true")

    report = sub.add_parser("report", help="Regenerate analysis/report from rollouts.csv")
    report.add_argument("rollouts")
    report.add_argument("--output-dir")
    report.add_argument("--bootstrap-samples", type=int, default=80)

    data = sub.add_parser("vla-data", help="Generate a LeRobotDataset v3 demonstration corpus")
    data.add_argument("--output-dir", default="artifacts/vla/dataset")
    data.add_argument("--repo-id", default="local/reality-gap-vla")
    data.add_argument("--scenario", choices=["language-pick-place", "peg-in-hole"], default="language-pick-place")
    data.add_argument("--episodes", type=int, default=8)
    data.add_argument("--seed", type=int, default=31)
    data.add_argument("--fps", type=int, default=10)
    data.add_argument("--image-size", type=int, default=256)
    data.add_argument("--images", action="store_true", help="Store PNG frames instead of encoded camera videos")
    data.add_argument(
        "--profile",
        choices=["nominal", "broad", "targeted"],
        default="nominal",
        help="Domain-randomization distribution used for demonstrations",
    )

    rollout = sub.add_parser("vla-rollout", help="Run a Qualia/LeRobot VLA checkpoint closed-loop")
    rollout.add_argument("--policy-path", required=True)
    rollout.add_argument("--dataset-root", required=True)
    rollout.add_argument("--dataset-repo-id", default="local/reality-gap-vla")
    rollout.add_argument("--device", default="cpu")
    rollout.add_argument("--output", default="artifacts/vla/rollout.mp4")
    rollout.add_argument("--seed", type=int, default=51)
    rollout.add_argument("--policy-fps", type=int, default=10)
    rollout.add_argument("--image-size", type=int, default=256)
    rollout.add_argument("--object-color", choices=["orange", "blue"], default="orange")
    rollout.add_argument("--target-color", choices=["green", "blue"], default="green")

    evaluation = sub.add_parser("vla-eval", help="Benchmark one or more VLA checkpoints under held-out gaps")
    evaluation.add_argument(
        "--policy",
        action="append",
        required=True,
        metavar="NAME=PATH",
        help="Policy label and checkpoint path; repeat to compare checkpoints",
    )
    evaluation.add_argument("--dataset-root", required=True)
    evaluation.add_argument("--dataset-repo-id", default="local/reality-gap-vla")
    evaluation.add_argument("--device", default="cpu")
    evaluation.add_argument("--output-dir", default="artifacts/vla/evaluation")
    evaluation.add_argument("--episodes-per-condition", type=int, default=4)
    evaluation.add_argument("--policy-fps", type=int, default=10)
    evaluation.add_argument("--image-size", type=int, default=256)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "demo":
        if args.scenario == "peg-in-hole":
            sim, nominal = load_peg_config(args.config or "configs/peg_in_hole.yaml")
            updates = {
                "hole_clearance_mm": args.clearance_mm,
                "perception_offset_x": None if args.perception_offset_x_mm is None else args.perception_offset_x_mm / 1000.0,
                "perception_offset_y": None if args.perception_offset_y_mm is None else args.perception_offset_y_mm / 1000.0,
                "peg_tilt_deg": args.peg_tilt_deg,
                "latency_ms": args.latency_ms,
            }
            params = replace(nominal, **{key: value for key, value in updates.items() if value is not None})
            result = run_peg_episode(params, sim, seed=sim.seed if args.seed is None else args.seed, video_path=args.output)
            detail = f"depth={result.insertion_depth_m * 1000:.1f} mm, peak_force={result.max_contact_force_n:.1f} N"
        elif args.scenario == "language-pick-place":
            config = load_config(args.config or "configs/default.yaml")
            task = LanguagePickTask(args.object_color, args.target_color)
            params = config.nominal
            result = run_scenario_episode(
                LanguagePickPlaceScenario(task),
                params,
                config.simulation,
                seed=config.simulation.seed if args.seed is None else args.seed,
                video_path=args.output,
            )
            detail = f"task='{task.instruction}', placement_error={result.placement_error_m:.3f} m"
        else:
            config = load_config(args.config or "configs/default.yaml")
            updates = {
                "camera_yaw_deg": args.camera_yaw,
                "latency_ms": args.latency_ms,
                "gripper_friction": args.gripper_friction,
            }
            params = replace(config.nominal, **{key: value for key, value in updates.items() if value is not None})
            result = run_episode(params, config.simulation, seed=config.simulation.seed if args.seed is None else args.seed, video_path=args.output)
            detail = f"placement_error={result.placement_error_m:.3f} m"
        print(f"{result.failure_mode}: success={result.success}, {detail}")
        print(f"video: {args.output}")
        return 0
    if args.command == "vla-data":
        simulation = load_config("configs/default.yaml").simulation
        output = generate_lerobot_dataset(
            args.output_dir,
            repo_id=args.repo_id,
            scenario_name=args.scenario,
            episodes=args.episodes,
            seed=args.seed,
            simulation=simulation,
            dataset_fps=args.fps,
            camera_width=args.image_size,
            camera_height=args.image_size,
            use_videos=not args.images,
            profile=args.profile,
        )
        print(f"LeRobotDataset v3: {output}")
        print(f"episodes={args.episodes} repo_id={args.repo_id}")
        return 0
    if args.command == "vla-rollout":
        from .vla.policies import LeRobotVLAPolicy
        from .vla.rollout import run_vla_episode

        config = load_config("configs/default.yaml")
        task = LanguagePickTask(args.object_color, args.target_color)
        policy = LeRobotVLAPolicy(
            args.policy_path,
            dataset_repo_id=args.dataset_repo_id,
            dataset_root=args.dataset_root,
            device=args.device,
        )
        result = run_vla_episode(
            LanguagePickPlaceScenario(task),
            GapParameters(),
            policy,
            config.simulation,
            seed=args.seed,
            policy_fps=args.policy_fps,
            camera_width=args.image_size,
            camera_height=args.image_size,
            video_path=args.output,
        )
        print(f"{result.failure_mode}: success={result.success}")
        print(f"mean inference latency={result.mean_inference_latency_ms:.1f} ms")
        print(f"video: {args.output}")
        return 0
    if args.command == "vla-eval":
        from .vla.evaluation import evaluate_policy_suite
        from .vla.policies import LeRobotVLAPolicy

        policies = {}
        for specification in args.policy:
            if "=" not in specification:
                raise ValueError("--policy must use NAME=PATH syntax")
            name, path = specification.split("=", 1)
            policies[name] = LeRobotVLAPolicy(
                path,
                dataset_repo_id=args.dataset_repo_id,
                dataset_root=args.dataset_root,
                device=args.device,
            )
        frame, report_path = evaluate_policy_suite(
            policies,
            args.output_dir,
            episodes_per_condition=args.episodes_per_condition,
            policy_fps=args.policy_fps,
            camera_size=args.image_size,
        )
        print(f"rollouts={len(frame)} mean_success={frame['success'].mean():.1%}")
        print(f"report: {report_path}")
        return 0
    if args.command == "sweep":
        config = load_config(args.config)
        frame = run_sweep(config, args.output_dir, episodes=args.episodes, render_selected=not args.no_render)
        analysis = analyze(frame, args.output_dir, seed=config.simulation.seed, bootstrap_samples=config.sweep.bootstrap_samples)
        report = generate_report(frame, analysis, args.output_dir)
        print(f"episodes={len(frame)} success_rate={frame['success'].mean():.1%}")
        print(f"report: {report}")
        return 0
    if args.command == "report":
        rollouts = Path(args.rollouts)
        output_dir = Path(args.output_dir) if args.output_dir else rollouts.parent
        frame = pd.read_csv(rollouts)
        analysis = analyze(frame, output_dir, bootstrap_samples=args.bootstrap_samples)
        print(f"report: {generate_report(frame, analysis, output_dir)}")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
