from __future__ import annotations

import jax.numpy as jnp


def contact_geom_pairs(contact):
    """Return the two geom ids for each MJX contact pair.

    MJX has changed this field name across versions. Recent versions expose
    `geom1` and `geom2`, while older/tutorial examples may expose `geom[..., 2]`.
    This small helper keeps the environment code independent of that detail.
    """

    geom = getattr(contact, "geom", None)
    if geom is not None:
        return geom[..., 0], geom[..., 1]
    return contact.geom1, contact.geom2


def named_contact_state(data, geom_ids, *, dist_threshold: float = 0.0):
    """Detect active contacts for a fixed list of foot/contact geoms.

    Args:
        data: An `mjx.Data` object.
        geom_ids: Array of geom ids to track, usually toe/heel contact geoms.
        dist_threshold: A contact is active when MuJoCo's signed distance is at
            or below this threshold. `0.0` means physical contact; a small
            positive value can be used as a near-contact sensor.

    Returns:
        A float array with one entry per `geom_ids`, containing 1.0 for active
        contact and 0.0 otherwise.
    """

    geom_ids = jnp.asarray(geom_ids, dtype=jnp.int32)
    geom1, geom2 = contact_geom_pairs(data.contact)
    dist = jnp.asarray(data.contact.dist)

    valid_pair = jnp.logical_and(geom1 >= 0, geom2 >= 0)
    active_pair = jnp.logical_and(valid_pair, dist <= dist_threshold)
    matches = jnp.logical_or(
        geom1[..., None] == geom_ids,
        geom2[..., None] == geom_ids,
    )
    active = jnp.any(jnp.logical_and(matches, active_pair[..., None]), axis=-2)
    return active.astype(jnp.float32)


def non_floor_collision(data, floor_geom_id: int, *, dist_threshold: float = 0.0):
    """Flag active contacts that do not involve the floor geom.

    This is a pragmatic self-collision proxy for RL rewards. It leaves normal
    foot-ground contacts alone and penalizes robot-robot contacts when MuJoCo
    reports them.
    """

    geom1, geom2 = contact_geom_pairs(data.contact)
    dist = jnp.asarray(data.contact.dist)
    floor_geom_id = jnp.asarray(floor_geom_id, dtype=jnp.int32)

    valid_pair = jnp.logical_and(geom1 >= 0, geom2 >= 0)
    active_pair = jnp.logical_and(valid_pair, dist <= dist_threshold)
    touches_floor = jnp.logical_or(geom1 == floor_geom_id, geom2 == floor_geom_id)
    return jnp.any(jnp.logical_and(active_pair, jnp.logical_not(touches_floor)))
