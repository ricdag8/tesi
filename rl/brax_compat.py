from __future__ import annotations


def install_jax_pmap_compat():
    """Install small JAX shims needed by older Brax releases.

    Some Brax versions still call `jax.device_put_replicated` and
    `jax.device_put_sharded`. Newer JAX releases removed those names in favor of
    `jax.device_put` with explicit `NamedSharding`. Keeping the shim here lets
    the project run with that Brax/JAX version combination without patching
    site-packages.
    """

    import numpy as np
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    def missing(name):
        try:
            getattr(jax, name)
        except AttributeError:
            return True
        return False

    if missing("device_put_replicated"):

        def device_put_replicated(x, devices):
            mesh = Mesh(np.array(devices), ("x",))
            sharding = NamedSharding(mesh, P("x"))
            return jax.tree_util.tree_map(
                lambda y: jax.device_put(jnp.stack([y] * len(devices)), sharding),
                x,
            )

        jax.device_put_replicated = device_put_replicated

    if missing("device_put_sharded"):

        def device_put_sharded(shards, devices):
            mesh = Mesh(np.array(devices), ("x",))
            sharding = NamedSharding(mesh, P("x"))
            return jax.tree_util.tree_map(
                lambda *xs: jax.device_put(jnp.stack(xs), sharding),
                *shards,
            )

        jax.device_put_sharded = device_put_sharded
