"""Read-only probe for the onboard plan: rebuild the 565 inputs from robot-side formulas,
then measure latency tolerance, start from home, zero command and motor load."""
import json, math, sys
from dataclasses import asdict
import numpy as np, onnx, torch
from onnx import numpy_helper as nh
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from testudog.control_law import HOME_JOINT_QPOS, JOINT_ORDER
from testudog.rl.mjlab import evaluate as ev
from testudog.rl.mjlab.tracking_go1 import go1_dog_ppo_cfg

RUN = "runs/testudog_dog_noisy_map_2026-11-03/"
CKPT, ONNX = RUN + "model_8998.pt", RUN + "2026-11-03_15-37-20.onnx"
EPISODES, SECONDS = int(sys.argv[1]), float(sys.argv[2])
torch.manual_seed(0)
init = {t.name: nh.to_array(t) for t in onnx.load(ONNX).graph.initializer}

types = list(ev.TASKS["dog_noisy"](play=False).scene.terrain.terrain_generator.sub_terrains)
print("terrains", types, flush=True)
want = [("flat", 0), ("rough", 5), ("stairs_up", 5)]
pick = lambda s: next(i for i, t in enumerate(types) if s in t)
cells = [(row, pick(name)) for name, row in want]
env = ev.build_env("dog_noisy", cells, EPISODES, 0.4, SECONDS, "cpu")
agent = go1_dog_ppo_cfg(experiment_name="x", max_iterations=1)
wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
runner = MjlabOnPolicyRunner(wrapped, asdict(agent), device="cpu")
runner.load(CKPT, load_cfg={"actor": True}, strict=True, map_location="cpu")
policy = runner.get_inference_policy(device="cpu")
scan_term = env.observation_manager.get_term_cfg("actor", "height_scan").func
robot, cmd, twist = env.scene["robot"], env.command_manager.get_term("motion"), env.command_manager.get_term("twist")
names = list(robot.joint_names)
print("model joint order", names, flush=True)
ids = [names.index(j) for j in JOINT_ORDER]
home_model = torch.tensor([HOME_JOINT_QPOS[JOINT_ORDER.index(n)] for n in names])
print("obs terms", env.observation_manager.active_terms["actor"], env.observation_manager.group_obs_term_dim["actor"], flush=True)

# -- 1. contract: every block rebuilt from what the robot would have --------------------
def qmul(a, b):
    w1, x1, y1, z1 = a.unbind(-1); w2, x2, y2, z2 = b.unbind(-1)
    return torch.stack((w1*w2-x1*x2-y1*y2-z1*z2, w1*x2+x1*w2+y1*z2-z1*y2, w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2), -1)
qinv = lambda q: q * torch.tensor([1., -1., -1., -1.])
def yaw_only(q):
    w, x, y, z = q.unbind(-1)
    yaw = torch.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    return torch.stack((torch.cos(yaw/2), 0*yaw, 0*yaw, torch.sin(yaw/2)), -1)
def mat(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack((1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y), 2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x), 2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)), -1).view(*q.shape[:-1], 3, 3)
def anchor_block(q_robot, q_clip):
    """Same maths as motion_anchor_ori_rel_b; a yaw on q_robot must cancel."""
    delta = yaw_only(qmul(q_robot, qinv(q_clip)))
    rel = qmul(qinv(q_robot), qmul(delta, q_clip))
    return mat(rel)[..., :2].reshape(q_robot.shape[0], -1)

scan_term.strength = 0.0
ev.place_on_tiles(env, cells, EPISODES, 0)
obs = wrapped.get_observations()
with torch.no_grad():
    for _ in range(6):
        obs, *_ = wrapped.step(policy(obs))
a = obs["actor"]
t = cmd.time_steps
report = {"obs_width": a.shape[1]}
clip_q, clip_qd = torch.tensor(init["joint_pos.1"]), torch.tensor(init["joint_vel.1"])
report["clip_q_table_model_order"] = float((a[:, 0:12] - clip_q[t]).abs().max())
report["clip_qd_table_model_order"] = float((a[:, 12:24] - clip_qd[t]).abs().max())
q_clip = torch.tensor(init["body_quat_w.1"])[t, 0]
q_robot = robot.data.root_link_quat_w
report["anchor_from_true_quat"] = float((a[:, 24:30] - anchor_block(q_robot, q_clip)).abs().max())
tilt = qmul(qinv(yaw_only(q_robot)), q_robot)  # what gravity + gyro give: yaw unknown
report["anchor_with_yaw_removed"] = float((a[:, 24:30] - anchor_block(tilt, q_clip)).abs().max())
report["ang_vel_body"] = float((a[:, 30:33] - robot.data.root_link_ang_vel_b).abs().max())
q, qd = robot.data.joint_pos, robot.data.joint_vel
report["joint_pos_JOINT_ORDER_true"] = float((a[:, 33:45] - (q[:, ids] - home_model[ids])).abs().max())
report["joint_pos_JOINT_ORDER_biased"] = float((a[:, 33:45] - (robot.data.joint_pos_biased[:, ids] - home_model[ids])).abs().max())
report["joint_pos_if_model_order"] = float((a[:, 33:45] - (q - home_model)).abs().max())
report["joint_vel_JOINT_ORDER"] = float((a[:, 45:57] - qd[:, ids]).abs().max())
report["actions_block"] = float((a[:, 57:69] - env.action_manager.action).abs().max())
report["twist_block"] = float((a[:, 69:72] - twist.command).abs().max())
sensor = env.scene[ev.__dict__.get("TERRAIN_SCAN", "terrain_scan")]
hit = sensor.data.hit_pos_w
base = robot.data.root_link_pos_w
exact = (base[:, 2:3] - hit[..., 2] - 0.35).clamp(-1, 1)
report["scan_formula"] = float((a[:, 72:] - exact).abs().max())
yaw = 2 * torch.atan2(yaw_only(q_robot)[:, 3], yaw_only(q_robot)[:, 0])
d = hit[0, :, :2] - base[0, :2]
c, s = math.cos(yaw[0]), math.sin(yaw[0])
xb, yb = c*d[:, 0] + s*d[:, 1], -s*d[:, 0] + c*d[:, 1]
report["scan_cell0_xy"], report["scan_cell1_xy"], report["scan_cell29_xy"], report["scan_last_xy"] = [
    (round(float(xb[i]), 3), round(float(yb[i]), 3)) for i in (0, 1, 29, 492)]
# ONNX weights in plain numpy against the checkpoint's policy.
x = (a.numpy() - init["policy.obs_normalizer._mean"]) / init["onnx::Div_47"]
elu = lambda v: np.where(v > 0, v, np.expm1(np.minimum(v, 0)))
for i in (0, 2, 4):
    x = elu(x @ init[f"policy.mlp.{i}.weight"].T + init[f"policy.mlp.{i}.bias"])
x = x @ init["policy.mlp.6.weight"].T + init["policy.mlp.6.bias"]
with torch.no_grad():
    report["onnx_vs_checkpoint"] = float(np.abs(x - policy(obs).numpy()).max())
print("CONTRACT", json.dumps(report, indent=1), flush=True)

# -- 2. behaviour on the three tiles ----------------------------------------------------
scan_term.strength = 1.0
n_tile = EPISODES
KP, KD, TAU = 60.0, 0.5, 9.0
home_frame = int(((clip_q - home_model).norm(dim=1)).argmin())
print("closest clip frame to home", home_frame, float((clip_q[home_frame] - home_model).abs().max()), flush=True)
results = {}

def condition(name, delay=0, body_noise=False, speed=0.4, home=False):
    ev.place_on_tiles(env, cells, EPISODES, 1)
    if home:
        ids_all = torch.arange(env.num_envs)
        robot.write_joint_state_to_sim(home_model.repeat(env.num_envs, 1), torch.zeros(env.num_envs, 12), env_ids=ids_all)
        cmd.time_steps[:] = home_frame
    start = robot.data.root_link_pos_w[:, :2].clone()
    alive = torch.ones(env.num_envs, dtype=torch.bool); fell = torch.zeros_like(alive)
    dist = torch.zeros(env.num_envs)
    fifo = [torch.zeros(env.num_envs, 12) for _ in range(delay)]
    last = torch.zeros(env.num_envs, 12)
    sq = torch.zeros(12); cnt = 0; sat = torch.zeros(12); raw = []; vmax = torch.zeros(12)
    obs = wrapped.get_observations()
    for _ in range(int(SECONDS / env.step_dt)):
        twist.vel_command_b[:] = torch.tensor([speed, 0.0, 0.0])
        o = obs["actor"]
        o[:, 69:72] = twist.vel_command_b
        o[:, 57:69] = last  # on the robot this is the policy's own last output
        if body_noise:
            for sl, m in ((slice(24, 30), .05), (slice(30, 33), .2), (slice(33, 45), .01), (slice(45, 57), 1.5)):
                o[:, sl] += (torch.rand_like(o[:, sl]) * 2 - 1) * m
        with torch.no_grad():
            act = policy(obs)
        last = act.clone()
        fifo.append(act); applied = fifo.pop(0)
        with torch.no_grad():
            obs, _, dones, extras = wrapped.step(applied)
        scale = torch.tensor([.25, .5, .8] * 4)
        target = home_model[ids] + applied * scale
        qj, vj = robot.data.joint_pos[:, ids], robot.data.joint_vel[:, ids]
        tau = KP * (target - qj) - KD * vj
        m = alive
        if m.any():
            sq += tau[m].clamp(-TAU, TAU).pow(2).sum(0); cnt += int(m.sum())
            sat += (tau[m].abs() > TAU).float().sum(0)
            raw.append(applied[m].abs()); vmax = torch.maximum(vmax, vj[m].abs().amax(0))
        ended = dones.bool() & alive
        to = extras.get("time_outs", torch.zeros_like(dones)).bool()
        fell |= ended & ~to; alive &= ~ended
        dist = torch.where(alive, torch.linalg.norm(robot.data.root_link_pos_w[:, :2] - start, dim=1), dist)
    r = torch.cat(raw)
    per = lambda v: [round(float(v[..., i::3].mean()), 2) for i in range(3)]  # hip, leg, knee
    out = {
        "fell_by_tile": [int(fell[i*n_tile:(i+1)*n_tile].sum()) for i in range(len(cells))], "of": n_tile,
        "dist_mean_by_tile": [round(float(dist[i*n_tile:(i+1)*n_tile].mean()), 2) for i in range(len(cells))],
        "tau_rms_hip_leg_knee": per((sq / cnt).sqrt()), "sat_pct_hip_leg_knee": per(100 * sat / cnt),
        "raw_action_p50_p99_max": [round(float(r.quantile(p)), 2) for p in (.5, .99)] + [round(float(r.max()), 2)],
        "joint_speed_max_hip_leg_knee": per(vmax),
    }
    results[name] = out
    print(name, json.dumps(out), flush=True)

condition("baseline_clip_pose")
condition("act_delay_20ms", delay=1)
condition("act_delay_40ms", delay=2)
condition("body_noise", body_noise=True)
condition("body_noise_delay_20ms", delay=1, body_noise=True)
condition("start_from_home", home=True)
condition("zero_command", speed=0.0)
condition("zero_command_from_home", speed=0.0, home=True)
json.dump({"contract": report, "behaviour": results, "home_frame": home_frame}, open(sys.argv[3], "w"), indent=1)
print("DONE", flush=True)
