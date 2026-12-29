"""A short, gravity-loaded Shadow Hand pinch of a free 50 mm cube."""

from importlib.metadata import distribution
from time import perf_counter

import mujoco
import numpy as np
import torch
import warp as wp
from mjlab.sim import MujocoCfg, Simulation, SimulationCfg
from rsl_rl.env import VecEnv
from tensordict import TensorDict

TASK = "ShadowHand-Block"
DIGITS = ("ff", "mf", "rf", "lf", "th")
WARMUP = 8
STEPS = 64


def block_simulation(cls: type[Simulation], count: int, device: str) -> Simulation:
    path = distribution("gymnasium-robotics").locate_file(
        "gymnasium_robotics/envs/assets/hand/manipulate_block.xml"
    )
    spec = mujoco.MjSpec.from_file(str(path))
    # Remove only the non-colliding goal marker (a second, visual free joint).
    spec.delete(spec.body("target"))
    model = spec.compile()
    assert (model.nq, model.nv, model.nu) == (31, 30, 20)
    assert model.joint("object:joint").qposadr[0] == 24
    cfg = SimulationCfg(
        mujoco=MujocoCfg(
            iterations=20, disableflags=("multiccd", "nativeccd", "island")
        ),
        nconmax=64,
        njmax=256,
    )
    return cls(count, cfg, model=model, device=device)


def pinch(model):
    # An open pinch in XML joint order. Close on CPU to obtain consistent
    # position AND velocity, then start all three engines without warm-starts.
    d = mujoco.MjData(model)
    d.qpos[:] = [
        0,
        0,
        0.218654,
        0.700678,
        0.678583,
        0.670235,
        0.077022,
        0.777942,
        0.655057,
        0.648579,
        -0.220076,
        0.701388,
        0.677964,
        0.670002,
        0.069655,
        -0.122234,
        0.436132,
        0.499936,
        0.499936,
        -0.000005,
        1.16713,
        0.126956,
        -0.114319,
        -0.602303,
        0.989,
        0.87,
        0.197,
        1,
        0,
        0,
        0,
    ]
    close = [0, 0] + [0, 0.4, 0.4] * 3 + [0] * 4 + [0.2, 0.4, 0, 0.4, -0.2]
    target = np.clip(
        d.qpos[model.actuator_trnid[:, 0]] + close, *model.actuator_ctrlrange.T
    )
    d.ctrl[:] = target.astype(np.float32)
    mujoco.mj_step(model, d, nstep=45)
    return tuple(x.astype(np.float32) for x in (d.qpos, d.qvel, d.ctrl))


def digit_map(model):
    names = [model.geom(i).name for i in range(model.ngeom)]
    return [
        next(
            (
                i
                for i, digit in enumerate(DIGITS)
                if name.startswith("robot0:C_" + digit)
            ),
            -1,
        )
        for name in names
    ]


@wp.kernel
def _count_digits(
    nacon: wp.array(dtype=wp.int32),
    world: wp.array(dtype=wp.int32),
    geom: wp.array2d(dtype=wp.int32),
    address: wp.array2d(dtype=wp.int32),
    digit: wp.array(dtype=wp.int32),
    cube: int,
    counts: wp.array2d(dtype=wp.int32),
):
    i = wp.tid()
    if i < nacon[0] and address[i, 0] >= 0:
        a = geom[i, 0]
        b = geom[i, 1]
        if a == cube or b == cube:
            finger = digit[a + b - cube]
            if finger >= 0:
                wp.atomic_add(counts, world[i], finger, 1)


class Grasp:
    """Read the packed contact prefix on the shared Torch/Warp stream."""

    def __init__(self, sim):
        self.sim = sim
        model = sim.mj_model
        self.start = tuple(torch.tensor(x, device=sim.device) for x in pinch(model))
        self.digits = digit_map(model)
        self.cube = model.geom("object").id
        self.counts = torch.zeros(
            (sim.num_envs, 5), dtype=torch.int32, device=sim.device
        )
        self.history = []
        d = sim.data
        c = d.contact
        self.capacity = c.worldid.shape[0]
        self.args = [
            wp.from_torch(t)
            for t in (
                d.nacon[:],
                c.worldid[:],
                c.geom[:],
                c.efc_address[:],
                torch.tensor(self.digits, device=sim.device, dtype=torch.int32),
            )
        ] + [self.cube, wp.from_torch(self.counts)]
        self.reset()

    def reset(self, ids=None):
        self.sim.reset(ids)
        index = slice(None) if ids is None else ids
        d = self.sim.data
        for field, value in zip((d.qpos, d.qvel, d.ctrl), self.start):
            field[index] = value

    def step(self):
        self.sim.step()
        self.counts.zero_()
        wp.launch(
            _count_digits, self.capacity, inputs=self.args, device=self.sim.wp_device
        )
        fingers = (self.counts > 0).sum(1, dtype=torch.int32)
        self.history.append(
            torch.stack(
                (
                    self.sim.data.nacon[0],
                    self.counts.sum(dtype=torch.int32),
                    fingers.min(),
                    fingers.sum(dtype=torch.int32),
                    self.sim.data.nefc[:].max(),
                )
            )
        )
        return fingers

    def stats(self):
        totals, hits, minimum, fingers, nefc = torch.stack(self.history).cpu().numpy().T
        self.history.clear()
        n = self.sim.num_envs
        assert totals.min() > 0 and totals.max() < self.capacity
        assert nefc.max() < self.sim.wp_data.njmax
        assert minimum.min() >= 2, f"Only {minimum.min()} digits in a world"
        assert torch.isfinite(self.sim.data.qpos[:]).all()
        assert torch.isfinite(self.sim.data.qvel[:]).all()
        return {
            "physics_steps_checked": len(totals),
            "min_nacon": int(totals.min()),
            "mean_contacts_per_world": float(totals.mean() / n),
            "mean_digit_contacts_per_world": float(hits.mean() / n),
            "min_distinct_digits": int(minimum.min()),
            "mean_distinct_digits": float(fingers.mean() / n),
            "peak_nefc": int(nefc.max()),
        }


def contact_parity(sim):
    g = Grasp(sim)
    d = mujoco.MjData(sim.mj_model)
    d.qpos[:], d.qvel[:], d.ctrl[:] = (x.cpu().numpy() for x in g.start)
    counts = []
    errors = np.zeros(2)
    data = sim.data
    for step in range(WARMUP + STEPS):
        mujoco.mj_step(sim.mj_model, d)
        g.step()
        pairs = sorted(map(tuple, d.contact.geom))
        assert all(c.efc_address >= 0 for c in d.contact)
        assert (
            len({g.digits[a + b - g.cube] for a, b in pairs if g.cube in (a, b)} - {-1})
            >= 2
        )
        counts.append(d.ncon)
        n = data.nacon.item()
        assert n == sim.num_envs * d.ncon, (step, n, d.ncon)
        world = data.contact.worldid[:n].cpu().numpy()
        geom = data.contact.geom[:n].cpu().numpy()
        for i in range(sim.num_envs):
            assert sorted(map(tuple, geom[world == i])) == pairs, (
                step,
                i,
                pairs,
                geom[world == i],
            )
        for j, field in enumerate(("qpos", "qvel")):
            diff = getattr(data, field).cpu().numpy() - getattr(d, field)
            errors[j] = np.maximum(errors[j], np.abs(diff).max())
    assert errors[0] < 1e-3 and errors[1] < 0.05, errors
    motion = float(np.linalg.norm(d.qpos[-7:-4] - g.start[0][-7:-4].cpu().numpy()))
    assert motion > 0.001
    return dict(
        g.stats(),
        nworld=sim.num_envs,
        cpu_ncon=counts,
        exact_pairs=True,
        max_abs_qpos=errors[0],
        max_abs_qvel=errors[1],
        cube_motion_m=motion,
    )


def contact_benchmark(cls, device):
    parity = contact_parity(block_simulation(cls, 4, device))
    print(parity, flush=True)
    rows = []
    for n in (64, 512, 2048, 4096):
        sim = block_simulation(cls, n, device)
        grasp = Grasp(sim)
        for _ in range(WARMUP):
            grasp.step()
        grasp.stats()
        torch.cuda.synchronize()
        start = perf_counter()
        for _ in range(STEPS):
            grasp.step()
        torch.cuda.synchronize()
        wall = perf_counter() - start
        free, total = torch.cuda.mem_get_info()
        stats = grasp.stats()
        np.testing.assert_allclose(
            sim.data.time[:].cpu(), (WARMUP + STEPS) * 0.002, atol=1e-5
        )
        row = dict(
            stats,
            nworld=n,
            steps=STEPS,
            wall_s=wall,
            graph=sim.use_cuda_graph,
            phys_fps=n * STEPS / wall,
            used_mib=(total - free) / 2**20,
        )
        print(row, flush=True)
        rows.append(row)
        del grasp, sim
    return {"parity": parity, "throughput": rows}


class BlockEnv(VecEnv):
    """Maintain a free grasp and rotate the block toward a specified orientation."""

    max_episode_length = 16

    def __init__(self, sim):
        self.sim = sim
        self.device = sim.device
        self.cfg = sim.cfg
        self.num_envs = sim.num_envs
        self.num_actions = sim.mj_model.nu
        self.grasp = Grasp(sim)
        self.episode_length_buf = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.long
        )
        self.bounds = torch.tensor(
            sim.mj_model.actuator_ctrlrange, device=self.device, dtype=torch.float32
        )
        self.goal = torch.tensor(
            [np.cos(0.09), np.sin(0.09), 0, 0], device=self.device, dtype=torch.float32
        )

    def get_observations(self):
        q = self.sim.data.qpos[:]
        delta = q[:, -7:-4] - self.grasp.start[0][-7:-4]
        obs = torch.cat(
            (
                q,
                0.05 * self.sim.data.qvel[:],
                100 * delta,
                10 * (self.goal - q[:, -4:]),
            ),
            -1,
        )
        return TensorDict({"actor": obs, "critic": obs}, batch_size=[self.num_envs])

    def step(self, actions):
        lo, hi = self.bounds.unbind(-1)
        ctrl = self.grasp.start[2] + 0.16 * actions.tanh()
        self.sim.data.ctrl[:] = ctrl.clamp(lo, hi)
        fingers = torch.stack([self.grasp.step() for _ in range(4)]).float().mean(0)
        q = self.sim.data.qpos[:]
        displacement = (q[:, -7:-4] - self.grasp.start[0][-7:-4]).square().sum(-1)
        rotation = 1 - (q[:, -4:] * self.goal).sum(-1).square().clamp_max(1)
        self.pose_errors = (displacement, rotation)
        reward = (fingers / 4).clamp_max(1) * torch.exp(
            -4000 * displacement - 100 * rotation
        )
        self.episode_length_buf += 1
        done = self.episode_length_buf >= self.max_episode_length
        ids = done.nonzero().flatten()
        if ids.numel():
            self.grasp.reset(ids)
            self.episode_length_buf[ids] = 0
        return self.get_observations(), reward, done.long(), {}

    @torch.inference_mode()
    def evaluate(self, runner):
        self.grasp.reset()
        self.episode_length_buf.zero_()
        policy = runner.get_inference_policy(device=self.device)
        obs = self.get_observations()
        scores = []
        angles = []
        offsets = []
        for _ in range(self.max_episode_length):
            obs, reward, _, _ = self.step(policy(obs))
            scores.append(reward.mean())
            displacement, rotation = self.pose_errors
            offsets.append(displacement.sqrt().mean())
            angles.append((2 * rotation.sqrt().asin()).mean())
        runner.alg.train_mode()
        return {
            "reward": torch.stack(scores).mean().item(),
            "mean_position_error_m": torch.stack(offsets).mean().item(),
            "mean_angle_error_rad": torch.stack(angles).mean().item(),
            **self.grasp.stats(),
        }
