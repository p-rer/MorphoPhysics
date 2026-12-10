from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter

from experiments.strand_dynamics.cosserat_dynamics import (
    ImplicitEulerOptions,
    RodDynamicState,
    implicit_euler_step,
)
from experiments.strand_dynamics.run_cosserat_dynamics import _build_case


def _capture_trajectory(
    node_count: int,
    dt: float,
    final_time: float,
) -> list[RodDynamicState]:
    if node_count < 3:
        raise ValueError("node_count must be at least three")
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be finite and positive")
    if not np.isfinite(final_time) or final_time <= 0.0:
        raise ValueError("final_time must be finite and positive")

    step_count = int(round(final_time / dt))
    if step_count < 1 or not np.isclose(
        step_count * dt, final_time, rtol=1e-8, atol=1e-12
    ):
        raise ValueError("final_time must be an integer multiple of dt")

    rod, mass, state = _build_case(node_count)
    options = ImplicitEulerOptions(
        max_iterations=35,
        relative_tolerance=2e-9,
        absolute_tolerance=1e-14,
        mass_damping=0.03,
        stiffness_damping=0.001,
        fixed_nodes=(0,),
    )

    trajectory = [state.copy()]
    gravity = np.array((0.0, -9.81, 0.0), dtype=np.float64)
    for step in range(step_count):
        result = implicit_euler_step(
            rod,
            state,
            mass,
            dt,
            gravity=gravity,
            options=options,
        )
        if not result.success:
            raise RuntimeError(
                f"Cosserat integration failed at step {step + 1}/{step_count}: "
                f"{result.diagnostics.status}"
            )
        state = result.state
        trajectory.append(state.copy())

    return trajectory


def _render_video(
    trajectory: Sequence[RodDynamicState],
    frame_indices: Sequence[int],
    output_path: Path,
    fps: int,
    dpi: int,
) -> None:
    if not frame_indices:
        raise ValueError("at least one frame index is required")
    if any(index < 0 or index >= len(trajectory) for index in frame_indices):
        raise IndexError("frame index is outside the captured trajectory")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(12.8, 7.2), dpi=dpi)
    ax = fig.add_subplot(111, projection="3d")
    ax.set_proj_type("ortho")
    ax.set_xlim(-0.45, 0.45)
    ax.set_ylim(-0.45, 0.45)
    ax.set_zlim(-0.05, 0.85)
    ax.set_box_aspect((1.0, 1.0, 1.0))
    ax.set_xticks(np.arange(-0.4, 0.401, 0.1))
    ax.set_yticks(np.arange(-0.4, 0.401, 0.1))
    ax.set_zticks(np.arange(0.0, 0.801, 0.1))
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title("Dynamic Cosserat rod — MorphoPhysics reference solver")
    ax.view_init(elev=20.0, azim=-55.0)
    ax.grid(True, alpha=0.3)

    initial_positions = trajectory[frame_indices[0]].positions
    line, = ax.plot(
        initial_positions[:, 0],
        initial_positions[:, 1],
        initial_positions[:, 2],
        linewidth=2.2,
    )
    nodes = ax.scatter(
        initial_positions[:, 0],
        initial_positions[:, 1],
        initial_positions[:, 2],
        s=13,
    )
    time_label = ax.text2D(0.02, 0.95, "", transform=ax.transAxes)

    writer = FFMpegWriter(
        fps=fps,
        codec="libx264",
        bitrate=2400,
        metadata={"title": "MorphoPhysics dynamic Cosserat rod"},
    )
    try:
        with writer.saving(fig, str(output_path), dpi):
            for frame_index in frame_indices:
                state = trajectory[frame_index]
                positions = state.positions
                line.set_data(positions[:, 0], positions[:, 1])
                line.set_3d_properties(positions[:, 2])
                nodes._offsets3d = (
                    positions[:, 0],
                    positions[:, 1],
                    positions[:, 2],
                )
                time_label.set_text(f"Simulation time: {state.time:.3f} s")
                writer.grab_frame()
    finally:
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Render the repository's implicit-Euler Cosserat-rod reference "
            "simulation at slow-motion and real-time playback rates."
        )
    )
    parser.add_argument("--nodes", type=int, default=21)
    parser.add_argument("--dt", type=float, default=1.0 / 240.0)
    parser.add_argument("--final-time", type=float, default=5.0)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--slowdown", type=float, default=5.0)
    parser.add_argument("--output-dir", type=Path, default=Path("build/cosserat-video"))
    parser.add_argument("--dpi", type=int, default=100)
    args = parser.parse_args()

    if args.fps < 1 or args.dpi < 1:
        raise SystemExit("fps and dpi must be positive integers")
    if not np.isfinite(args.slowdown) or args.slowdown <= 1.0:
        raise SystemExit("slowdown must be finite and greater than one")
    if not FFMpegWriter.isAvailable():
        raise SystemExit("FFmpeg is required to write MP4 output")

    realtime_steps_per_frame = 1.0 / (args.fps * args.dt)
    slow_steps_per_frame = realtime_steps_per_frame / args.slowdown
    realtime_stride = int(round(realtime_steps_per_frame))
    slow_stride = int(round(slow_steps_per_frame))
    if (
        realtime_stride < 1
        or slow_stride < 1
        or not np.isclose(realtime_steps_per_frame, realtime_stride, rtol=1e-8, atol=1e-8)
        or not np.isclose(slow_steps_per_frame, slow_stride, rtol=1e-8, atol=1e-8)
    ):
        raise SystemExit(
            "dt, fps, and slowdown must produce integer solver steps per video frame"
        )

    trajectory = _capture_trajectory(args.nodes, args.dt, args.final_time)
    step_count = len(trajectory) - 1

    slow_indices = list(range(0, step_count + 1, slow_stride))
    realtime_indices = list(range(0, step_count + 1, realtime_stride))
    if slow_indices[-1] != step_count:
        slow_indices.append(step_count)
    if realtime_indices[-1] != step_count:
        realtime_indices.append(step_count)

    slow_path = args.output_dir / "cosserat_slow_motion.mp4"
    realtime_path = args.output_dir / "cosserat_realtime.mp4"
    _render_video(trajectory, slow_indices, slow_path, args.fps, args.dpi)
    _render_video(trajectory, realtime_indices, realtime_path, args.fps, args.dpi)


if __name__ == "__main__":
    main()
