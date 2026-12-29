"""MuJoCo-Ektro physics for mjlab 1.5.3 with shared MUSA sensor views."""

from __future__ import annotations

import os
import warnings
from collections.abc import Callable
from dataclasses import dataclass, is_dataclass
from typing import TYPE_CHECKING, Any

import mujoco
import mujoco_ektro as me
import mujoco_warp as mw
import torch
import warp as wp
from mjlab.managers.event_manager import RecomputeLevel
from mjlab.sensor.sensor_context import SensorContext
from mjlab.sim import Simulation, WarpBridge
from mjlab.utils.nan_guard import NanGuard

import ektro as ek
from ektro.ext import to_torch

if TYPE_CHECKING:
    from mjlab.entity.variants import VariantMetadata


class _TensorView(WarpBridge[Any]):
    """Cache DLPack views while retaining mjlab's read-only field semantics."""

    def __getattr__(self, name: str) -> Any:
        if name in self._wrapped_cache:
            return self._wrapped_cache[name]
        value = getattr(self._struct, name)
        if isinstance(value, ek.EkArray):
            tensor = to_torch(value, copy=False)
            if (
                self._nworld
                and getattr(value, "_is_batched", False)
                and value.shape[0] == 1
            ):
                tensor = tensor.expand(self._nworld, *tensor.shape[1:])
            result = tensor
        elif is_dataclass(value):
            result = _TensorView(value, self._nworld)
        else:
            return value
        self._wrapped_cache[name] = result
        return result

    @property
    def struct(self) -> Any:
        # RayCastSensor.raycast_kernel passes these to mujoco_warp.rays.
        return self._wrapped_cache.get("_sensor", self._struct)


@dataclass(frozen=True)
class CameraPoses:
    """Warp aliases of live Ektro poses, accepted by MusaBatchCamera.render."""

    nworld: int
    geom_xpos: wp.array
    geom_xmat: wp.array
    xpos: wp.array
    xmat: wp.array


class EktroSimulation(Simulation):
    """Use Ektro for all physics and retain mjlab's Warp terrain raycasts."""

    def _init_with_variants(
        self, spec: mujoco.MjSpec, variant_info: list[tuple[str, VariantMetadata]]
    ) -> None:
        raise NotImplementedError(
            "Ektro does not support mjlab per-world mesh variants"
        )

    def _init_with_model(self, model: mujoco.MjModel) -> None:
        if self.wp_device.is_cpu or not self.wp_device.runtime.is_musa_enabled:
            raise ValueError("EktroSimulation requires a warp-musa GPU device")
        self.ek_device = f"musa:{self.wp_device.ordinal}"
        self._mj_model = model
        self._mj_data = mujoco.MjData(model)
        mujoco.mj_forward(model, self._mj_data)
        self._wp_model = me.put_model(model, device=self.ek_device)
        self.cfg.apply_wp_opt(self._wp_model.opt)
        self._wp_data = me.put_data(
            model,
            self._mj_data,
            nworld=self.num_envs,
            nconmax=self.cfg.nconmax,
            njmax=self.cfg.njmax,
            device=self.ek_device,
        )
        self._model_bridge = _TensorView(self._wp_model, self.num_envs)
        self._data_bridge = _TensorView(self._wp_data)
        self._reset_mask_wp = ek.zeros(self.num_envs, dtype=bool, device=self.ek_device)
        self._reset_mask = to_torch(self._reset_mask_wp, copy=False)
        self._sensor_context: SensorContext | None = None
        self._camera: tuple[mw.Model, CameraPoses] | None = None
        self.nan_guard = NanGuard(self.cfg.nan_guard, self.num_envs, model)
        self.use_cuda_graph = os.getenv("MJLAB_EKTRO_GRAPH", "1") != "0"
        # Allocate Data-keyed solver, transmission and integrator scratch outside any
        # capture arena. Otherwise a second capture borrows the first graph's
        # scratch, which becomes invalid on domain-randomization recapture.
        self._wp_model.opt.graph_conditional = self.use_cuda_graph
        self._run(me.step)
        self._run(me.reset_data)
        self._run(me.forward)
        self.create_graph()

    def camera_inputs(self) -> tuple[mw.Model, CameraPoses]:
        """Return reusable (render metadata, live poses) on the shared Warp stream."""
        if self._camera is None:
            with wp.ScopedDevice(self.wp_device):
                metadata = mw.put_model(self.mj_model)
                poses = CameraPoses(
                    self.num_envs,
                    wp.from_torch(self.data.geom_xpos, dtype=wp.vec3),
                    wp.from_torch(self.data.geom_xmat, dtype=wp.mat33),
                    wp.from_torch(self.data.xpos, dtype=wp.vec3),
                    wp.from_torch(self.data.xmat, dtype=wp.mat33),
                )
                self._camera = metadata, poses
                self._bind_materials()
        return self._camera

    def _bind_materials(self) -> None:
        """Expose per-world appearance/size randomization to rays and cameras."""
        if self._camera is None:
            return
        metadata, _ = self._camera
        for name in self._expanded_fields.intersection(
            {"geom_size", "geom_rgba", "mat_rgba"}
        ):
            target = getattr(metadata, name)
            if target is not None and target.size:
                value = to_torch(getattr(self._wp_model, name), copy=False)
                setattr(metadata, name, wp.from_torch(value, dtype=target.dtype))

    def set_sensor_context(self, ctx: SensorContext) -> None:
        if ctx.has_cameras or self.mj_model.nflex:
            raise NotImplementedError("Use MusaBatchCamera with rigid Ektro scenes")
        self._sensor_context = ctx
        model, poses = self.camera_inputs()
        self._model_bridge._wrapped_cache["_sensor"] = model
        self._data_bridge._wrapped_cache["_sensor"] = poses

    def _sense_kernel(self) -> None:
        ctx = self._sensor_context
        assert ctx is not None
        model, poses = self.camera_inputs()
        mw.refit_bvh(model, poses, ctx.render_context)
        for sensor in ctx.raycast_sensors:
            sensor.raycast_kernel(rc=ctx.render_context)

    def expand_model_fields(self, fields: tuple[str, ...]) -> None:
        new = set(fields) - self._expanded_fields
        if not new:
            return
        # Ask Ektro to allocate correctly typed batched arrays, including
        # zero-length tendon fields. Keep existing randomized fields intact.
        if self.num_envs > 1:
            batch = me.put_model(
                self.mj_model,
                batch_sizes=dict.fromkeys(new, self.num_envs),
                device=self.ek_device,
            )
            for name in new:
                setattr(self._wp_model, name, getattr(batch, name))
        self._expanded_fields.update(new)
        self._model_bridge.clear_cache()
        self._bind_materials()
        if self._sensor_context is not None:
            self._sensor_context.recreate(self.mj_model, self._expanded_fields)
            self.set_sensor_context(self._sensor_context)
        self.create_graph()

    def _reset_selected(self, model: me.Model, data: me.Data) -> None:
        me.reset_data(model, data, reset=self._reset_mask_wp)

    def create_graph(self) -> None:
        """Recapture after allocation changes. Never replay stale pointers."""
        self.step_graph = self.forward_graph = self.reset_graph = self.sense_graph = (
            None
        )
        self.parallel_reset = False
        # For short sparse Newton solves on S5000 the masked fixed graph avoids
        # expensive per-iteration conditional dispatch without changing the cap.
        opt = self._wp_model.opt
        short_sparse = (
            self._wp_model.is_sparse
            and opt.solver == int(mujoco.mjtSolver.mjSOL_NEWTON)
            and opt.iterations <= 10
        )
        conditional = os.getenv("MJLAB_EKTRO_CONDITIONAL", "0" if short_sparse else "1")
        opt.graph_conditional = self.use_cuda_graph and conditional != "0"
        ek.synchronize(self.ek_device)
        if not self.use_cuda_graph:
            return

        def capture(fn: Callable[[me.Model, me.Data], None]) -> ek.Graph:
            with ek.ScopedCapture(device=self.ek_device) as scope:
                fn(self._wp_model, self._wp_data)
            if scope.graph is None:
                raise RuntimeError("ScopedCapture returned no graph")
            return scope.graph

        try:
            self.step_graph = capture(me.step)
            self.forward_graph = capture(me.forward)
            # Scanning a full empty buffer costs more than a serial reset on
            # free hands. Default to the measured large contact workloads.
            large_batch = self.num_envs >= 512 and (
                self._wp_model.is_sparse or self._wp_model.ntree > 1
            )
            parallel = os.getenv(
                "MJLAB_EKTRO_PARALLEL_RESET", "1" if large_batch else "0"
            )
            if self._wp_data.naconmax and self._wp_data.njmax and parallel != "0":
                from .contact_reset import reset_selected

                try:
                    self.reset_graph = capture(
                        lambda m, d: reset_selected(m, d, self._reset_mask_wp)
                    )
                    self.parallel_reset = True
                except (RuntimeError, ValueError) as exc:
                    warnings.warn(f"Using stock Ektro reset: {exc}", stacklevel=2)
            if self.reset_graph is None:
                self.reset_graph = capture(self._reset_selected)
        except (RuntimeError, ValueError) as exc:
            warnings.warn(
                f"Ektro graph unavailable, using eager physics: {exc}", stacklevel=2
            )
            self.use_cuda_graph = False
            self._wp_model.opt.graph_conditional = False
            self.step_graph = self.forward_graph = self.reset_graph = None

    def _wait_for_torch(self) -> None:
        torch.cuda.current_stream(self.device).synchronize()

    def _run(
        self, fn: Callable[[me.Model, me.Data], None], graph: ek.Graph | None = None
    ) -> None:
        # Ektro 1.0 has no external MUSA stream API. Fence both producers.
        self._wait_for_torch()
        if graph is None:
            fn(self._wp_model, self._wp_data)
        else:
            ek.capture_launch(graph)
        ek.synchronize(self.ek_device)

    def recompute_constants(self, level: RecomputeLevel) -> None:
        self._run(getattr(me, level.name))

    def forward(self) -> None:
        self._run(me.forward, self.forward_graph)

    def step(self) -> None:
        with self.nan_guard.watch(self.data):
            self._run(me.step, self.step_graph)

    def step_n(self, count: int) -> None:
        """Repeat physics only, with no intervening observation or control writes."""
        if count < 1:
            raise ValueError("count must be positive")
        if self.nan_guard.enabled or self.step_graph is None:
            for _ in range(count):
                self.step()
            return
        self._wait_for_torch()
        try:
            for _ in range(count):
                ek.capture_launch(self.step_graph)
        finally:
            ek.synchronize(self.ek_device)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        self._reset_mask.fill_(env_ids is None)
        if env_ids is not None:
            self._reset_mask[env_ids] = True
        self._run(self._reset_selected, self.reset_graph)
