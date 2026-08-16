from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys

import pandas as pd

from .analysis import analyze
from .config import load_config
from .reporting import generate_report
from .scenarios.peg_in_hole import load_peg_config
from .simulation import run_episode, run_peg_episode
from .sweep import run_sweep


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="reality-gap", description="Profile task-specific reality gaps in rendered MuJoCo workcells.")
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="Render one episode")
    demo.add_argument("--scenario", choices=["pick-place", "peg-in-hole"], default="pick-place")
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

    sweep = sub.add_parser("sweep", help="Run randomized episodes and create a report")
    sweep.add_argument("--config", default="configs/default.yaml")
    sweep.add_argument("--output-dir", default="artifacts/run")
    sweep.add_argument("--episodes", type=int)
    sweep.add_argument("--no-render", action="store_true")

    report = sub.add_parser("report", help="Regenerate analysis/report from rollouts.csv")
    report.add_argument("rollouts")
    report.add_argument("--output-dir")
    report.add_argument("--bootstrap-samples", type=int, default=80)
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
