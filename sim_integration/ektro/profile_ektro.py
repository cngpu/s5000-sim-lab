"""Opt-in host wall attribution for one training process, without extra GPU fences."""

from collections import defaultdict
from contextlib import ExitStack, contextmanager
from time import perf_counter_ns
from unittest.mock import patch

import ektro as ek


@contextmanager
def profile_training(sim, raw, runner, report):
    """Accumulate inclusive and self time. Asynchronous work is charged at waits."""
    samples = defaultdict(lambda: [0, 0, 0])
    stack = []

    @contextmanager
    def measure(name):
        frame = [name, 0]
        stack.append(frame)
        start = perf_counter_ns()
        try:
            yield
        finally:
            elapsed = perf_counter_ns() - start
            stack.pop()
            if stack:
                stack[-1][1] += elapsed
            row = samples[name]
            row[0] += 1
            row[1] += elapsed
            row[2] += elapsed - frame[1]

    with ExitStack() as patches:

        def wrap(obj, attr, name, physics=False):
            original = getattr(obj, attr)

            def timed(*args, **kwargs):
                label = name
                if physics:
                    if not stack or not stack[-1][0].startswith("sim."):
                        return original(*args, **kwargs)
                    label = stack[-1][0] + "." + name
                with measure(label):
                    return original(*args, **kwargs)

            patches.enter_context(patch.object(obj, attr, timed))

        for method in (
            "step",
            "step_n",
            "forward",
            "reset",
            "recompute_constants",
            "sense",
        ):
            wrap(sim, method, "sim." + method)
        wrap(sim, "_wait_for_torch", "torch_wait", True)
        wrap(ek, "capture_launch", "launch", True)
        wrap(ek, "synchronize", "ektro_wait", True)
        watch = sim.nan_guard.watch

        @contextmanager
        def timed_watch(data):
            with measure("nan_guard.enter"):
                cm = watch(data)
                cm.__enter__()
            try:
                yield
            except BaseException as exc:
                if not cm.__exit__(type(exc), exc, exc.__traceback__):
                    raise
            else:
                with measure("nan_guard.exit"):
                    cm.__exit__(None, None, None)

        patches.enter_context(patch.object(sim.nan_guard, "watch", timed_watch))
        wrap(runner.alg, "update", "ppo.update")
        wrap(runner.alg, "act", "ppo.act")
        wrap(runner.alg, "process_env_step", "ppo.process_env_step")
        wrap(runner.alg, "compute_returns", "ppo.compute_returns")
        if raw is not None:
            wrap(raw, "step", "env.step")
            wrap(raw, "_reset_idx", "env.reset_idx")
            for manager, methods in {
                "action": ["process_action", "apply_action"],
                "reward": ["compute"],
                "observation": ["compute"],
                "termination": ["compute"],
                "metrics": ["compute", "compute_substep"],
                "command": ["compute"],
                "event": ["apply"],
            }.items():
                for method in methods:
                    wrap(
                        getattr(raw, manager + "_manager"),
                        method,
                        manager + "." + method,
                    )
            wrap(raw.scene, "write_data_to_sim", "scene.write_data_to_sim")
            wrap(raw.scene, "update", "scene.update")
            wrap(raw.scene["robot"], "_apply_actuator_controls", "robot.actuators")
        else:
            wrap(runner.env, "step", "env.step")
            wrap(runner.env, "get_observations", "env.observations")
        with measure("learn"):
            yield
    report.update(
        {
            name: {"calls": n, "total_ms": total / 1e6, "self_ms": own / 1e6}
            for name, (n, total, own) in sorted(samples.items())
        }
    )
