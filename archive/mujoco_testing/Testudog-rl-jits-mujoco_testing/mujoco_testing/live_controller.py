#!/usr/bin/env python3
"""Live interactive quadruped control with a PS5 DualSense controller.

Opens two windows:
1. MuJoCo viewer - real-time 3D visualization of the quadruped
2. Pygame window - controller input visualization with joystick positions and commands

Left stick controls forward/backward (Y axis) and lateral strafing (X axis).
Right stick X axis controls yaw (turning).

Usage:
    uv run python live_controller.py
    uv run python live_controller.py --model_path output/model
    uv run python live_controller.py --right_x_axis 3  # if triggers occupy axes 2/5
"""

import argparse
import os
import sys
import time

os.environ.setdefault("XLA_FLAGS", "--xla_gpu_triton_gemm_any=True")

import jax
import mujoco
import mujoco.viewer
import numpy as np
import pygame
from dotenv import load_dotenv
from jax import numpy as jp

load_dotenv()

from brax import envs
from brax.io import model as brax_model
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks

from barkour_env import (
    BARKOUR_ROOT_PATH,
    ENV_NAME,
    make_networks_factory,
    register_environment,
)

# The .env file sets MUJOCO_GL=egl for headless MJX rendering, but the
# interactive viewer needs GLFW.  MJX runs on JAX/XLA and ignores MUJOCO_GL,
# so removing it only affects the native MuJoCo renderer (which we need on GLFW).
# This MUST come after all imports because barkour_env.py calls load_dotenv()
# at module scope, which would re-inject MUJOCO_GL=egl.
os.environ.pop("MUJOCO_GL", None)


# ── Command limits (from BarkourEnv.sample_command) ──────────────────────────

X_VEL_RANGE = (-0.6, 1.5)  # m/s
Y_VEL_RANGE = (-0.8, 0.8)  # m/s
ANG_VEL_RANGE = (-0.7, 0.7)  # rad/s

# ── Visualization constants ──────────────────────────────────────────────────

VIZ_WIDTH = 540
VIZ_HEIGHT = 540
BG_COLOR = (25, 25, 30)
TEXT_COLOR = (220, 220, 220)
DIM_COLOR = (120, 120, 130)
ACCENT_COLOR = (0, 200, 120)
WARN_COLOR = (255, 80, 80)
VEL_COLOR = (80, 180, 255)


# ── Utility functions ────────────────────────────────────────────────────────


def apply_deadzone(value: float, deadzone: float) -> float:
    """Apply deadzone and rescale so output is 0 at edge and 1 at full tilt."""
    if abs(value) < deadzone:
        return 0.0
    sign = 1.0 if value > 0 else -1.0
    return sign * (abs(value) - deadzone) / (1.0 - deadzone)


def parse_args():
    p = argparse.ArgumentParser(
        description="Live quadruped control with a PS5 DualSense controller."
    )
    p.add_argument(
        "--model_path",
        default="output/model",
        help="Path to saved brax model params (default: output/model).",
    )
    p.add_argument(
        "--x_vel_max",
        type=float,
        default=1.0,
        help="Max forward velocity for full stick deflection in m/s (default: 1.0).",
    )
    p.add_argument(
        "--y_vel_max",
        type=float,
        default=0.8,
        help="Max lateral velocity for full stick deflection in m/s (default: 0.8).",
    )
    p.add_argument(
        "--ang_vel_max",
        type=float,
        default=0.7,
        help="Max angular velocity for full stick deflection in rad/s (default: 0.7).",
    )
    p.add_argument(
        "--deadzone",
        type=float,
        default=0.08,
        help="Joystick deadzone threshold (default: 0.08).",
    )
    p.add_argument(
        "--left_x_axis",
        type=int,
        default=0,
        help="Pygame axis index for left stick X (default: 0).",
    )
    p.add_argument(
        "--left_y_axis",
        type=int,
        default=1,
        help="Pygame axis index for left stick Y (default: 1).",
    )
    p.add_argument(
        "--right_x_axis",
        type=int,
        default=2,
        help="Pygame axis index for right stick X (default: 2). Try 3 if triggers are on axes 2/5.",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Initial random seed (default: 0).",
    )
    p.add_argument(
        "--diag",
        action="store_true",
        help="Run policy response diagnostic before launching the viewer.",
    )
    return p.parse_args()


# ── Pygame drawing helpers ───────────────────────────────────────────────────


def draw_stick_circle(surface, cx, cy, radius, stick_x, stick_y, label, font):
    """Draw a joystick visualization: circle background, crosshair, position dot."""
    # Background circle
    pygame.draw.circle(surface, (45, 45, 50), (cx, cy), radius)
    pygame.draw.circle(surface, (70, 70, 80), (cx, cy), radius, 2)

    # Crosshair lines
    pygame.draw.line(surface, (40, 40, 45), (cx - radius, cy), (cx + radius, cy), 1)
    pygame.draw.line(surface, (40, 40, 45), (cx, cy - radius), (cx, cy + radius), 1)

    # Position dot with color based on deflection magnitude
    mag = min(1.0, (stick_x**2 + stick_y**2) ** 0.5)
    dot_r = int(50 + mag * 200)
    dot_g = max(0, int(200 - mag * 150))
    dot_b = max(0, int(80 - mag * 60))
    dot_color = (min(255, dot_r), dot_g, dot_b)

    dx = int(cx + stick_x * radius * 0.85)
    dy = int(cy + stick_y * radius * 0.85)
    pygame.draw.circle(surface, dot_color, (dx, dy), 9)
    pygame.draw.circle(surface, (255, 255, 255), (dx, dy), 9, 2)

    # Label below circle
    lbl = font.render(label, True, DIM_COLOR)
    surface.blit(lbl, (cx - lbl.get_width() // 2, cy + radius + 8))


def draw_bar(surface, x, y, w, h, value, vmin, vmax, label, font):
    """Draw a horizontal bar meter for a command value with zero-centered reference."""
    # Background
    pygame.draw.rect(surface, (45, 45, 50), (x, y, w, h))

    # Zero reference line
    span = vmax - vmin
    if span > 0:
        zero_x = x + int((-vmin / span) * w)
    else:
        zero_x = x + w // 2
    pygame.draw.line(surface, (70, 70, 80), (zero_x, y), (zero_x, y + h), 1)

    # Value bar
    norm = (value - vmin) / span if span > 0 else 0.5
    val_x = x + int(norm * w)
    if val_x >= zero_x:
        pygame.draw.rect(surface, ACCENT_COLOR, (zero_x, y + 2, val_x - zero_x, h - 4))
    else:
        pygame.draw.rect(surface, (200, 140, 40), (val_x, y + 2, zero_x - val_x, h - 4))

    # Border
    pygame.draw.rect(surface, (70, 70, 80), (x, y, w, h), 1)

    # Label above bar
    txt = font.render(f"{label}: {value:+.2f}", True, TEXT_COLOR)
    surface.blit(txt, (x, y - 18))


def draw_visualization(
    surface,
    fonts,
    left_x,
    left_y,
    right_x,
    x_vel,
    y_vel,
    ang_vel,
    status,
    raw_axes,
    step_count,
    fps,
    axis_cfg,
    robot_pos=None,
    robot_vel=None,
    total_dist=0.0,
    cam_mode="track",
):
    """Render the full controller visualization frame."""
    font_large, font_small, font_tiny = fonts
    surface.fill(BG_COLOR)

    # ── Title ──
    title = font_large.render("Quadruped Controller", True, TEXT_COLOR)
    surface.blit(title, (VIZ_WIDTH // 2 - title.get_width() // 2, 12))

    # ── Joystick circles ──
    stick_radius = 65
    draw_stick_circle(
        surface, 145, 130, stick_radius, left_x, left_y, "Left Stick (Move)", font_tiny
    )
    draw_stick_circle(
        surface, 395, 130, stick_radius, right_x, 0.0, "Right Stick (Turn)", font_tiny
    )

    # ── Command bars ──
    bar_top = 238
    bar_w = 280
    bar_h = 14
    draw_bar(
        surface,
        30,
        bar_top,
        bar_w,
        bar_h,
        x_vel,
        X_VEL_RANGE[0],
        X_VEL_RANGE[1],
        "X Vel (m/s)",
        font_small,
    )
    draw_bar(
        surface,
        30,
        bar_top + 40,
        bar_w,
        bar_h,
        y_vel,
        Y_VEL_RANGE[0],
        Y_VEL_RANGE[1],
        "Y Vel (m/s)",
        font_small,
    )
    draw_bar(
        surface,
        30,
        bar_top + 80,
        bar_w,
        bar_h,
        ang_vel,
        ANG_VEL_RANGE[0],
        ANG_VEL_RANGE[1],
        "Ang Vel (rad/s)",
        font_small,
    )

    # ── Status / info (right column) ──
    status_color = WARN_COLOR if "RESET" in status else ACCENT_COLOR
    surface.blit(
        font_small.render(f"Status: {status}", True, status_color), (340, bar_top)
    )
    surface.blit(
        font_tiny.render(f"Step: {step_count}   FPS: {fps:.0f}", True, DIM_COLOR),
        (340, bar_top + 22),
    )

    # ── Raw axes (for debugging / axis identification) ──
    if raw_axes:
        # First row of axes
        row1 = "  ".join(f"{i}:{v:+.2f}" for i, v in enumerate(raw_axes[:4]))
        surface.blit(
            font_tiny.render(f"Axes: {row1}", True, DIM_COLOR), (30, bar_top + 115)
        )
        if len(raw_axes) > 4:
            row2 = "  ".join(
                f"{i}:{v:+.2f}" for i, v in enumerate(raw_axes[4:], start=4)
            )
            surface.blit(
                font_tiny.render(f"      {row2}", True, DIM_COLOR), (30, bar_top + 132)
            )

    # ── Axis mapping display ──
    lx_i, ly_i, rx_i = axis_cfg
    mapping_str = f"Mapping: LX=axis{lx_i}  LY=axis{ly_i}  RX=axis{rx_i}"
    surface.blit(font_tiny.render(mapping_str, True, (80, 80, 90)), (30, bar_top + 152))

    # ── Robot telemetry section ──
    telem_top = bar_top + 175
    surface.blit(font_small.render("Robot Telemetry", True, VEL_COLOR), (30, telem_top))
    if robot_pos is not None:
        pos_str = (
            f"Pos: X={robot_pos[0]:+.2f}  Y={robot_pos[1]:+.2f}  Z={robot_pos[2]:.3f}"
        )
        surface.blit(font_tiny.render(pos_str, True, TEXT_COLOR), (30, telem_top + 20))
    if robot_vel is not None:
        speed = (robot_vel[0] ** 2 + robot_vel[1] ** 2) ** 0.5
        vel_str = (
            f"Vel: X={robot_vel[0]:+.2f}  Y={robot_vel[1]:+.2f}  |V|={speed:.2f} m/s"
        )
        # Color speed text: green if moving, dim if stationary
        vel_text_color = ACCENT_COLOR if speed > 0.1 else DIM_COLOR
        surface.blit(
            font_tiny.render(vel_str, True, vel_text_color), (30, telem_top + 35)
        )

        # Speed bar (0 to 1.5 m/s scale)
        bar_x, bar_y, bar_w2, bar_h2 = 30, telem_top + 52, 280, 10
        pygame.draw.rect(surface, (45, 45, 50), (bar_x, bar_y, bar_w2, bar_h2))
        fill_w = int(min(1.0, speed / 1.5) * bar_w2)
        if fill_w > 0:
            pygame.draw.rect(surface, VEL_COLOR, (bar_x, bar_y + 1, fill_w, bar_h2 - 2))
        pygame.draw.rect(surface, (70, 70, 80), (bar_x, bar_y, bar_w2, bar_h2), 1)
        surface.blit(
            font_tiny.render(f"Speed  0 {'':.<20s} 1.5 m/s", True, DIM_COLOR),
            (bar_x, bar_y + 12),
        )

    dist_str = f"Distance: {total_dist:.2f}m"
    surface.blit(font_tiny.render(dist_str, True, TEXT_COLOR), (340, telem_top + 20))
    cam_str = f"Camera: {cam_mode}"
    cam_color = VEL_COLOR if cam_mode == "fixed" else DIM_COLOR
    surface.blit(font_tiny.render(cam_str, True, cam_color), (340, telem_top + 35))

    # ── Help bar at bottom ──
    surface.blit(
        font_tiny.render(
            "L1/R1: Reset  Circle: Quit  Triangle: Still  Square: Camera",
            True,
            (80, 80, 90),
        ),
        (30, VIZ_HEIGHT - 25),
    )


# ── Main ─────────────────────────────────────────────────────────────────────


def main():
    args = parse_args()

    print("=" * 60)
    print("  Quadruped Live Controller")
    print("=" * 60)

    # ── Initialize pygame and detect controller ──────────────────────────────

    print("\nInitializing controller...")
    pygame.init()
    pygame.joystick.init()

    if pygame.joystick.get_count() == 0:
        print("ERROR: No controller detected.")
        print("  Connect a DualSense via USB or Bluetooth.")
        print("  Verify on Linux: ls /dev/input/js*")
        pygame.quit()
        sys.exit(1)

    joystick = pygame.joystick.Joystick(0)
    joystick.init()
    n_axes = joystick.get_numaxes()
    n_buttons = joystick.get_numbuttons()

    print(f"  Controller : {joystick.get_name()}")
    print(f"  Axes       : {n_axes}")
    print(f"  Buttons    : {n_buttons}")

    # Validate axis indices
    for name, idx in [
        ("left_x_axis", args.left_x_axis),
        ("left_y_axis", args.left_y_axis),
        ("right_x_axis", args.right_x_axis),
    ]:
        if idx >= n_axes:
            print(f"ERROR: --{name}={idx} but controller only has {n_axes} axes.")
            print(f"  Available axes: 0..{n_axes - 1}")
            pygame.quit()
            sys.exit(1)

    print(
        f"  Axis map   : LX=axis{args.left_x_axis}  LY=axis{args.left_y_axis}  RX=axis{args.right_x_axis}"
    )

    # Create the visualization window
    screen = pygame.display.set_mode((VIZ_WIDTH, VIZ_HEIGHT))
    pygame.display.set_caption("Controller Visualization")
    fonts = (
        pygame.font.SysFont("monospace", 20, bold=True),
        pygame.font.SysFont("monospace", 14),
        pygame.font.SysFont("monospace", 12),
    )

    # ── Initialize MJX environment ───────────────────────────────────────────

    print("\nInitializing MJX environment...")
    register_environment()
    eval_env = envs.get_environment(ENV_NAME)

    # ── Load native MuJoCo model for the 3D viewer ──────────────────────────

    print("Loading native MuJoCo model for viewer...")
    # Use scene.xml for richer visuals; DOFs match scene_mjx.xml
    viewer_xml = (BARKOUR_ROOT_PATH / "scene.xml").as_posix()
    mj_model = mujoco.MjModel.from_xml_path(viewer_xml)
    mj_data = mujoco.MjData(mj_model)

    # Sanity check: DOF dimensions must match between MJX env and native model
    mjx_nq = eval_env.sys.nq
    mjx_nv = eval_env.sys.nv
    assert mj_model.nq == mjx_nq, (
        f"qpos dimension mismatch: viewer model nq={mj_model.nq}, MJX env nq={mjx_nq}"
    )
    assert mj_model.nv == mjx_nv, (
        f"qvel dimension mismatch: viewer model nv={mj_model.nv}, MJX env nv={mjx_nv}"
    )
    print(f"  DOFs       : nq={mj_model.nq}  nv={mj_model.nv}")

    # ── Load trained policy ──────────────────────────────────────────────────

    print(f"Loading policy from: {args.model_path}")
    params = brax_model.load_params(args.model_path)

    network_factory = make_networks_factory()
    ppo_network = network_factory(
        eval_env.observation_size,
        eval_env.action_size,
        preprocess_observations_fn=running_statistics.normalize,
    )
    make_inference_fn = ppo_networks.make_inference_fn(ppo_network)
    inference_fn = make_inference_fn(params)
    jit_inference_fn = jax.jit(inference_fn)

    jit_reset = jax.jit(eval_env.reset)
    jit_step = jax.jit(eval_env.step)

    # ── JIT warmup (first call triggers compilation) ─────────────────────────

    print("\nJIT compiling (this may take 30-60 seconds on first run)...")
    rng = jax.random.PRNGKey(args.seed)
    state = jit_reset(rng)
    command = jp.array([0.0, 0.0, 0.0])
    state.info["command"] = command

    # Trigger compilation of inference + step
    act_rng, rng = jax.random.split(rng)
    ctrl, _ = jit_inference_fn(state.obs, act_rng)
    state = jit_step(state, ctrl)
    jax.block_until_ready(state.obs)
    print("JIT compilation complete.")

    # ── Diagnostic: test if the policy actually responds to commands ─────
    if args.diag:
        print("\n--- Policy Response Diagnostic ---")

        def run_diagnostic(label, cmd, n_settle=15, n_steps=200):
            """Run n_steps with a fixed command and measure displacement."""
            d_rng = jax.random.PRNGKey(42)
            d_state = jit_reset(d_rng)
            d_cmd = jp.array(cmd)
            for _ in range(n_settle):
                d_state.info["command"] = d_cmd
                d_rng_a, d_rng = jax.random.split(d_rng)
                d_ctrl, _ = jit_inference_fn(d_state.obs, d_rng_a)
                d_state = jit_step(d_state, d_ctrl)
                d_state.info["command"] = d_cmd
            start_pos = np.array(d_state.pipeline_state.q[0:3])
            for i in range(n_steps):
                d_state.info["command"] = d_cmd
                d_rng_a, d_rng = jax.random.split(d_rng)
                d_ctrl, _ = jit_inference_fn(d_state.obs, d_rng_a)
                d_state = jit_step(d_state, d_ctrl)
                d_state.info["command"] = d_cmd
                if (i + 1) % 50 == 0:
                    p = np.array(d_state.pipeline_state.q[0:3])
                    d = p - start_pos
                    t = (i + 1) * 0.02
                    print(
                        f"    t={t:.1f}s  pos=[{p[0]:.3f},{p[1]:.3f},{p[2]:.3f}]  disp=[{d[0]:.3f},{d[1]:.3f},{d[2]:.3f}]"
                    )
            end_pos = np.array(d_state.pipeline_state.q[0:3])
            disp = end_pos - start_pos
            dist_xy = float(np.linalg.norm(disp[:2]))
            elapsed = n_steps * 0.02
            avg_vel = dist_xy / elapsed if elapsed > 0 else 0
            print(
                f"  [{label}] cmd={cmd}  disp_xy={dist_xy:.3f}m in {elapsed:.1f}s  avg_vel={avg_vel:.3f} m/s"
            )
            return dist_xy

        # Test A: evaluate.py style — set command once, don't re-override
        print("  Test A: evaluate.py style (set cmd once, no re-override)...")
        d_rng = jax.random.PRNGKey(42)
        d_state = jit_reset(d_rng)
        d_cmd_a = jp.array([1.0, 0.0, 0.0])
        d_state.info["command"] = d_cmd_a
        start_a = np.array(d_state.pipeline_state.q[0:3])
        for i in range(200):
            d_rng_a, d_rng = jax.random.split(d_rng)
            d_ctrl, _ = jit_inference_fn(d_state.obs, d_rng_a)
            d_state = jit_step(d_state, d_ctrl)
            if (i + 1) % 50 == 0:
                p = np.array(d_state.pipeline_state.q[0:3])
                d = p - start_a
                t = (i + 1) * 0.02
                print(
                    f"    t={t:.1f}s  pos=[{p[0]:.3f},{p[1]:.3f},{p[2]:.3f}]  disp=[{d[0]:.3f},{d[1]:.3f},{d[2]:.3f}]"
                )
        end_a = np.array(d_state.pipeline_state.q[0:3])
        disp_a = float(np.linalg.norm((end_a - start_a)[:2]))
        print(
            f"  [eval-style forward] disp_xy={disp_a:.3f}m in 4.0s  avg_vel={disp_a / 4:.3f} m/s\n"
        )

        print("  Test B: live_controller style (set cmd every step + re-override)...")
        run_diagnostic("live-style forward", [1.0, 0.0, 0.0])
        print()
        print("  Test C: stand still (control)...")
        run_diagnostic("stand still", [0.0, 0.0, 0.0])
        print()
        print("  Test D: lateral left...")
        run_diagnostic("lateral left", [0.0, 0.5, 0.0])
        print()
        print("  Test E: turning CCW...")
        run_diagnostic("turning CCW", [0.0, 0.0, 0.5])
        print()
        print("--- End Diagnostic ---\n")

    # Fresh reset for clean start
    rng = jax.random.PRNGKey(args.seed)
    state = jit_reset(rng)
    state.info["command"] = command

    # Run 15 settling steps so the 15-frame observation history fills with our
    # zero command instead of the random one from reset().
    for _ in range(15):
        state.info["command"] = command
        act_rng, rng = jax.random.split(rng)
        ctrl, _ = jit_inference_fn(state.obs, act_rng)
        state = jit_step(state, ctrl)
        state.info["command"] = command

    # Sync initial state to the native MuJoCo model
    mj_data.qpos[:] = np.array(state.pipeline_state.q)
    mj_data.qvel[:] = np.array(state.pipeline_state.qd)
    mujoco.mj_forward(mj_model, mj_data)

    # ── Launch MuJoCo 3D viewer ──────────────────────────────────────────────

    print("\nLaunching MuJoCo viewer...")
    viewer = mujoco.viewer.launch_passive(mj_model, mj_data)

    # Camera setup — support toggling between tracking and fixed.
    # We use mjCAMERA_TRACKING (viewer built-in) instead of mjCAMERA_FIXED
    # with the XML "track" camera, because mjCAMERA_FIXED can produce black
    # frames on some platforms (Wayland/EGL).
    torso_body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "torso")
    cam_mode = "track"  # "track" or "fixed"

    def set_camera_tracking():
        """Set camera to follow the robot using the viewer's tracking mode."""
        nonlocal cam_mode
        with viewer.lock():
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = torso_body_id
            viewer.cam.distance = 3.0
            viewer.cam.azimuth = 90
            viewer.cam.elevation = -25
        cam_mode = "track"

    def set_camera_fixed():
        """Set camera to a fixed world-space position so movement is visible."""
        nonlocal cam_mode
        with viewer.lock():
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            viewer.cam.distance = 5.0
            viewer.cam.azimuth = 90
            viewer.cam.elevation = -30
            viewer.cam.lookat[:] = [0.0, 0.0, 0.2]
        cam_mode = "fixed"

    set_camera_tracking()
    print(f"  Camera mode: {cam_mode} (press Square to toggle)")

    # Initial sync so the viewer renders the scene (clears the "Loading..." splash)
    viewer.sync()

    print("\n  Ready! Use the controller to move the quadruped.")
    print("  Controls: L-stick=move  R-stick=turn  Square=camera  L1/R1=reset")
    print("  Close the MuJoCo viewer window or press Circle to quit.\n")

    # ── Main control loop ────────────────────────────────────────────────────

    env_dt = eval_env.dt  # 0.02s = 50 Hz
    step_count = 0
    fps = 0.0
    fps_timer = time.time()
    fps_frame_count = 0
    status = "RUNNING"
    reset_cooldown = 0
    # Telemetry tracking
    prev_pos = np.array(state.pipeline_state.q[0:3])
    total_dist = 0.0
    robot_vel_smooth = np.array([0.0, 0.0, 0.0])
    cam_toggle_cooldown = 0

    try:
        while viewer.is_running():
            loop_start = time.time()

            # ── Poll pygame events ──
            quit_requested = False
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    quit_requested = True
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    quit_requested = True
            if quit_requested:
                break

            # ── Read controller axes ──
            raw_axes = [joystick.get_axis(i) for i in range(n_axes)]

            left_x = apply_deadzone(raw_axes[args.left_x_axis], args.deadzone)
            left_y = apply_deadzone(raw_axes[args.left_y_axis], args.deadzone)
            right_x = apply_deadzone(raw_axes[args.right_x_axis], args.deadzone)

            # Map stick deflections to velocity commands.
            # Stick conventions: up/left = negative axis value.
            # Environment conventions: forward = +x, left = +y, CCW = +ang.
            raw_x_vel = -left_y  # stick up (negative) -> forward (positive)
            raw_y_vel = -left_x  # stick left (negative) -> strafe left (positive)
            raw_ang_vel = (
                -right_x
            )  # stick left (negative) -> turn left / CCW (positive)

            # Scale with asymmetric forward/backward range
            if raw_x_vel >= 0:
                x_vel = raw_x_vel * args.x_vel_max
            else:
                x_vel = raw_x_vel * 0.6  # backward capped at 0.6 m/s

            y_vel = raw_y_vel * args.y_vel_max
            ang_vel = raw_ang_vel * args.ang_vel_max

            # Clamp to the environment's safe command ranges
            x_vel = float(np.clip(x_vel, *X_VEL_RANGE))
            y_vel = float(np.clip(y_vel, *Y_VEL_RANGE))
            ang_vel = float(np.clip(ang_vel, *ANG_VEL_RANGE))

            # ── Read buttons ──
            manual_reset = False

            # Circle button (index 1 on DualSense) -> quit
            if n_buttons > 1 and joystick.get_button(1):
                break

            # L1 (4) or R1 (5) -> manual reset
            if n_buttons > 5 and (joystick.get_button(4) or joystick.get_button(5)):
                manual_reset = True

            # Triangle (2) -> force stand still
            if n_buttons > 2 and joystick.get_button(2):
                x_vel, y_vel, ang_vel = 0.0, 0.0, 0.0

            # Square (3) -> toggle camera mode
            if cam_toggle_cooldown > 0:
                cam_toggle_cooldown -= 1
            if n_buttons > 3 and joystick.get_button(3) and cam_toggle_cooldown == 0:
                if cam_mode == "track":
                    set_camera_fixed()
                else:
                    set_camera_tracking()
                cam_toggle_cooldown = 25  # debounce ~0.5s

            # ── Update command and step the environment ──
            command = jp.array([x_vel, y_vel, ang_vel])
            state.info["command"] = command

            act_rng, rng = jax.random.split(rng)
            ctrl, _ = jit_inference_fn(state.obs, act_rng)
            state = jit_step(state, ctrl)
            step_count += 1

            # Re-override command in case the env's step function resampled it
            state.info["command"] = command

            # ── Compute telemetry ──
            cur_pos = np.array(state.pipeline_state.q[0:3])
            step_disp = cur_pos - prev_pos
            instant_vel = step_disp / env_dt
            alpha = 0.15  # exponential smoothing factor
            robot_vel_smooth = alpha * instant_vel + (1 - alpha) * robot_vel_smooth
            total_dist += float(np.linalg.norm(step_disp[:2]))
            prev_pos = cur_pos

            # ── Diagnostics (every ~1 second at 50 Hz) ──
            if step_count % 50 == 0:
                speed = float(np.linalg.norm(robot_vel_smooth[:2]))
                print(
                    f"  [Step {step_count:5d}] "
                    f"cmd=[{x_vel:+.2f},{y_vel:+.2f},{ang_vel:+.2f}]  "
                    f"pos=[{cur_pos[0]:.2f},{cur_pos[1]:.2f}]  "
                    f"vel={speed:.2f}m/s  dist={total_dist:.1f}m",
                    flush=True,
                )

            # ── Handle termination (robot fell) or manual reset ──
            done = state.done.item() > 0.5

            if done or manual_reset:
                if done:
                    status = "RESET (fell over)"
                    reset_cooldown = 50  # ~1 second at 50 Hz
                else:
                    status = "RESET (manual)"
                    reset_cooldown = 25

                # Reset with a time-seeded RNG so each reset is different
                rng = jax.random.PRNGKey(int(time.time() * 1000) % (2**31))
                state = jit_reset(rng)
                state.info["command"] = command
                # Settle obs history so policy doesn't chase reset's random cmd
                for _ in range(15):
                    state.info["command"] = command
                    act_rng, rng = jax.random.split(rng)
                    ctrl, _ = jit_inference_fn(state.obs, act_rng)
                    state = jit_step(state, ctrl)
                    state.info["command"] = command
                # Reset telemetry after settling
                prev_pos = np.array(state.pipeline_state.q[0:3])
                total_dist = 0.0
                robot_vel_smooth = np.array([0.0, 0.0, 0.0])
                step_count = 0
            elif reset_cooldown > 0:
                reset_cooldown -= 1
                if reset_cooldown == 0:
                    status = "RUNNING"

            # ── Sync MJX state to native MuJoCo model for rendering ──
            # Per MuJoCo docs: mjData modifications don't need the viewer lock.
            # The passive viewer only reads mjData during sync() calls.
            mj_data.qpos[:] = np.array(state.pipeline_state.q)
            mj_data.qvel[:] = np.array(state.pipeline_state.qd)
            mujoco.mj_forward(mj_model, mj_data)
            viewer.sync()

            # ── Update pygame controller visualization ──
            draw_visualization(
                screen,
                fonts,
                left_x,
                left_y,
                right_x,
                x_vel,
                y_vel,
                ang_vel,
                status,
                raw_axes,
                step_count,
                fps,
                axis_cfg=(args.left_x_axis, args.left_y_axis, args.right_x_axis),
                robot_pos=cur_pos,
                robot_vel=robot_vel_smooth,
                total_dist=total_dist,
                cam_mode=cam_mode,
            )
            pygame.display.flip()

            # ── FPS measurement ──
            fps_frame_count += 1
            now = time.time()
            if now - fps_timer >= 1.0:
                fps = fps_frame_count / (now - fps_timer)
                fps_timer = now
                fps_frame_count = 0

            # ── Maintain real-time pacing at environment dt ──
            elapsed = time.time() - loop_start
            sleep_time = env_dt - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        print("Shutting down...")
        if viewer.is_running():
            viewer.close()
        pygame.quit()
        print("Done.")


if __name__ == "__main__":
    main()
