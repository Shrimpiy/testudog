"""Hardware numbers for a checkpoint in the Testudog-DogReady task, 0-40 ms motor delay on.
Torque is what the simulator applied (qfrc_actuator). Run from the repo root:

    python docs/dog_ready_probe.py <checkpoint.pt> <out.json> [--walk-only]
    python docs/dog_ready_probe.py <checkpoint.pt> <out.json> --rate-test   # 32 robots per tile
"""
import json, sys
from dataclasses import asdict
import torch
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from testudog.control_law import HOME_JOINT_QPOS, JOINT_ORDER
from testudog.rl.mjlab import evaluate as ev
from testudog.rl.mjlab.tracking_go1 import go1_dog_ppo_cfg

CHECKPOINT, OUT = sys.argv[1:3]
WALK_ONLY = "--walk-only" in sys.argv
RATE_TEST = "--rate-test" in sys.argv
ROBOTS = 32 if RATE_TEST else 8  # per tile
torch.manual_seed(0)
types = list(ev.TASKS["dog_ready"](play=False).scene.terrain.terrain_generator.sub_terrains)
pick = lambda s: next(i for i, t in enumerate(types) if s in t)
tiles = [("flat", 0), ("rough", 5), ("stairs_up", 5)]
cells = [(row, pick(name)) for name, row in tiles]
env = ev.build_env("dog_ready", cells, ROBOTS, 0.4, 40.0, "cpu")
agent = go1_dog_ppo_cfg(experiment_name="x", max_iterations=1)
wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
runner = MjlabOnPolicyRunner(wrapped, asdict(agent), device="cpu")
runner.load(CHECKPOINT, load_cfg={"actor": True}, strict=True, map_location="cpu")
policy = runner.get_inference_policy(device="cpu")
robot = env.scene["robot"]
twist = env.command_manager.get_term("twist")
names = list(robot.joint_names)
home = torch.tensor([HOME_JOINT_QPOS[JOINT_ORDER.index(n)] for n in names])
per_joint = lambda v: [round(float(v[i::3].mean()), 2) for i in range(3)]  # hip, leg, knee
by_tile = lambda v: [round(float(v[i * ROBOTS:(i + 1) * ROBOTS].float().mean()), 3) for i in range(len(tiles))]


def scenario(name, phases, from_home=False, rate=None):
    """phases: (seconds, forward speed); speed 0 means told to stand, as in training.
    rate limits the command as the onboard controller does (units per second)."""
    ev.place_on_tiles(env, cells, ROBOTS, 1)
    if from_home:
        robot.write_joint_state_to_sim(home.repeat(env.num_envs, 1), torch.zeros(env.num_envs, 12), env_ids=torch.arange(env.num_envs))
    alive = torch.ones(env.num_envs, dtype=torch.bool)
    fell = torch.zeros_like(alive)
    obs = wrapped.get_observations()
    out = []
    now = 0.0
    for seconds, speed in phases:
        fell_before = fell.clone()
        sq, sat, count, speed_sq = torch.zeros(12), torch.zeros(12), 0, torch.zeros(12)
        steps = int(seconds / env.step_dt)
        settle = min(50, steps // 4)  # leave the transition out of the drift
        start = None
        for step in range(steps):
            if step == settle:
                start = robot.data.root_link_pos_w[:, :2].clone()
            now = speed if rate is None else now + min(max(speed - now, -rate * env.step_dt), rate * env.step_dt)
            twist.vel_command_b[:] = torch.tensor([now, 0.0, 0.0])
            twist.is_standing_env[:] = now == 0.0
            with torch.no_grad():
                obs, _, dones, extras = wrapped.step(policy(obs))
            tau, qd = robot.data.qfrc_actuator, robot.data.joint_vel
            if alive.any():
                sq += tau[alive].pow(2).sum(0); sat += (tau[alive].abs() >= 8.99).float().sum(0)
                speed_sq += qd[alive].pow(2).sum(0); count += int(alive.sum())
            ended = dones.bool() & alive
            fell |= ended & ~extras.get("time_outs", torch.zeros_like(dones)).bool()
            alive &= ~ended
        moved = torch.linalg.norm(robot.data.root_link_pos_w[:, :2] - start, dim=1)
        moved = torch.where(alive, moved, torch.zeros_like(moved))
        out.append({
            "seconds": seconds, "speed": speed,
            "fell_in_phase_by_tile": [int((fell & ~fell_before)[i * ROBOTS:(i + 1) * ROBOTS].sum()) for i in range(len(tiles))],
            "moved_m_by_tile": by_tile(moved),
            "moved_m_max": round(float(moved.max()), 3),
            "tau_rms_hip_leg_knee": per_joint((sq / max(count, 1)).sqrt()),
            "sat_pct_hip_leg_knee": per_joint(100 * sat / max(count, 1)),
            "joint_speed_rms_hip_leg_knee": per_joint((speed_sq / max(count, 1)).sqrt()),
        })
    print(name, json.dumps(out), flush=True)
    return {"phases": out, "fell_by_tile": [int(fell[i * ROBOTS:(i + 1) * ROBOTS].sum()) for i in range(len(tiles))], "of": ROBOTS}


results = {"tiles": [t[0] for t in tiles], "checkpoint": CHECKPOINT, "joint_order": names}
CYCLES = [(3.0, 0.0), (4.0, 0.4), (4.0, 0.0), (4.0, 0.4), (4.0, 0.0), (4.0, 0.8), (4.0, 0.0)]
if RATE_TEST:
    results["cycles_jump"] = scenario("cycles_jump", CYCLES, from_home=True)
    results["cycles_limited"] = scenario("cycles_limited", CYCLES, from_home=True, rate=0.8)
else:
    results["walk_0.4"] = scenario("walk_0.4", [(12.0, 0.4)])
    results["walk_0.8"] = scenario("walk_0.8", [(12.0, 0.8)])
    if not WALK_ONLY:
        results["stand"] = scenario("stand", [(11.0, 0.0)], from_home=True)
        results["cycles"] = scenario("cycles", CYCLES, from_home=True)
json.dump(results, open(OUT, "w"), indent=1)
print("DONE", flush=True)
