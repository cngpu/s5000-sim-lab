"""Stable masked contact compaction for MuJoCo-Ektro 3.10.0."""

from dataclasses import fields, replace

import mujoco_ektro as me

import ektro as ek


@ek.kernel
def _mark(
    reset: ek.array[bool],
    nacon: ek.array[ek.int32],
    world: ek.array[ek.int32],
    keep: ek.array[ek.int32],
):
    i = ek.tid()
    keep[i] = 0
    if i < nacon[0]:
        w = world[i]
        if w >= 0 and not reset[w]:
            keep[i] = 1


@ek.kernel
def _remap(
    prefix: ek.array[ek.int32],
    world: ek.array[ek.int32],
    addresses: ek.array2d[ek.int32],
    nefc: ek.array[ek.int32],
    ids: ek.array2d[ek.int32],
    nacon: ek.array[ek.int32],
):
    # One owner per constraint. Non-contact constraints can also have small IDs.
    w, row = ek.tid()
    if w == 0 and row == 0:
        nacon[0] = prefix[prefix.shape[0] - 1]
    if row < nefc[w]:
        src = ids[w, row]
        if src > 0 and src < prefix.shape[0]:  # noqa: SIM102 - guard device indexing
            if prefix[src] > prefix[src - 1] and world[src] == w:
                for j in range(addresses.shape[1]):
                    if addresses[src, j] == row:
                        ids[w, row] = prefix[src] - 1


@ek.kernel
def _move(
    prefix: ek.array[ek.int32],
    snapshot: ek.array2d[ek.int32],
    field: ek.array2d[ek.int32],
):
    src = ek.tid()
    if src > 0 and prefix[src] > prefix[src - 1]:
        dest = prefix[src] - 1
        if dest != src:
            for j in range(field.shape[1]):
                field[dest, j] = snapshot[src, j]


def reset_selected(model, data, reset):
    """Capture a scan and parallel copies in place of the one-lane compactor."""
    n = data.naconmax
    device = data.qpos.device
    c = data.contact
    prefix = ek.empty(n, dtype=ek.int32, device=device)
    ek.launch(_mark, dim=n, args=[reset, data.nacon, c.worldid, prefix], device=device)
    ek.array_scan(prefix, prefix)
    ek.launch(
        _remap,
        dim=data.efc.id.shape,
        args=[prefix, c.worldid, c.efc_address, data.nefc, data.efc.id, data.nacon],
        device=device,
    )
    # Contact columns are contiguous scalar, vector or matrix rows of 32-bit
    # words. Snapshot each source before scattering to overlapping destinations.
    for info in fields(c):
        column = getattr(c, info.name)
        if not column.size:
            continue
        if column.shape[0] != n or column.nbytes % (4 * n):
            raise ValueError(f"Unexpected contact layout: {info.name}")
        view = column.view(ek.int32, shape=(n, column.nbytes // (4 * n)))
        snapshot = ek.empty_like(view)
        ek.copy(snapshot, view)
        ek.launch(_move, dim=n, args=[prefix, snapshot, view], device=device)
    # Only the masked contact branch uses naconmax in 3.10.0. Share every
    # array with the real Data, including the freshly updated reverse IDs.
    me.reset_data(model, replace(data, naconmax=0), reset=reset)
