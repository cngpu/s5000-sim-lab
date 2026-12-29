"""S5000 regression checks for the captured reset, recapture and eager fallback."""

import warnings
from dataclasses import fields
from unittest.mock import patch

import torch

import ektro as ek
from ektro.ext import to_torch

from .hand_contact import Grasp, block_simulation


def verify_reset(cls, device):
    sim = block_simulation(cls, 512, device)
    assert sim.use_cuda_graph and sim.parallel_reset
    grasp = Grasp(sim)
    d = sim.data
    contact = sim.wp_data.contact
    tensors = {
        f.name: to_torch(getattr(contact, f.name), copy=False)
        for f in fields(contact)
        if getattr(contact, f.name).size
    }
    tensors.update(
        nacon=d.nacon,
        nefc=d.nefc,
        ids=d.efc.id,
        qpos=d.qpos,
        qvel=d.qvel,
        ctrl=d.ctrl,
        time=d.time,
    )
    rows = torch.arange(sim.num_envs, device=device)
    cases = []
    for selected in (rows[:0], rows[::2], rows[-1:], rows[1:], rows):
        grasp.reset()
        for _ in range(4):
            sim.step()
        assert d.nacon.item() > sim.num_envs
        before = {k: t.clone() for k, t in tensors.items()}
        # Use the vendor's one-lane implementation on exactly the same ordering.
        sim._reset_mask.zero_()
        sim._reset_mask[selected] = True
        sim._run(sim._reset_selected)
        expected = {k: t.clone() for k, t in tensors.items()}
        for k, t in tensors.items():
            t.copy_(before[k])
        sim.reset(selected)
        for k, t in tensors.items():
            # Check inactive tails and NaN payloads bit for bit, too.
            assert torch.equal(t.view(torch.uint8), expected[k].view(torch.uint8)), k
        cases.append({"reset": selected.numel(), "remaining_contacts": d.nacon.item()})

    metadata, _ = sim.camera_inputs()
    sim.expand_model_fields(("geom_rgba", "geom_size"))
    assert sim.parallel_reset
    for name in ("geom_rgba", "geom_size"):
        assert getattr(metadata, name).ptr == getattr(sim.model, name).data_ptr()
    grasp.reset()
    sim.step()
    recorded = d.qpos.clone()
    with (
        patch.object(ek, "ScopedCapture", side_effect=RuntimeError("test fallback")),
        warnings.catch_warnings(record=True) as events,
    ):
        warnings.simplefilter("always")
        sim.create_graph()
        assert any("test fallback" in str(w.message) for w in events)
    assert not sim.use_cuda_graph
    grasp.reset()
    sim.step()
    torch.testing.assert_close(d.qpos, recorded, rtol=1e-5, atol=1e-5)
    return {
        "bitwise_matches": cases,
        "columns": list(tensors),
        "material_rebind": True,
        "recapture": True,
        "eager_fallback": True,
    }
