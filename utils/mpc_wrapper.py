from functools import partial

import jax
import jax.numpy as jnp
import mujoco
from mujoco import mjx
from mujoco.mjx._src.dataclasses import PyTreeNode

from mpx.jax_ocp_solvers.jax_ocp_solvers import optimizers
import mpx.utils.offline_solver as offline_solver
import mpx.utils.mpc_utils as mpc_utils


class MPCData(PyTreeNode):
    """Carry state for the pure functional MPC API.

    Every field must be annotated as a jax array: with mjx's PyTreeNode a
    field whose annotation is not `jax.Array` becomes static treedef
    metadata, so any change to its value (e.g. gait scheduling updating
    `step_freq`/`duty_factor` at runtime) would retrigger a full
    trace+compile of every jitted consumer on each new value.
    """

    dt: jnp.ndarray
    duty_factor: jnp.ndarray
    step_freq: jnp.ndarray
    step_height: jnp.ndarray
    contact_time: jnp.ndarray
    liftoff: jnp.ndarray
    X0: jnp.ndarray
    U0: jnp.ndarray
    V0: jnp.ndarray
    W: jnp.ndarray


mpx_data = MPCData


#come notiamo qui, si va a risolvere il problema usando l'approssimazione hessiana
def build_solver_step(config, cost, dynamics, hessian_approx, limited_memory):
    solver_mode = getattr(config, "solver_mode", "primal_dual")

    if solver_mode == "primal_dual":
        solver = partial(optimizers.mpc, cost, dynamics, hessian_approx, limited_memory)

        #e poi finalmente facciamo il solve del nostro problema
        def solve(reference, parameter, W, x0, X0, U0, V0):
            return solver(reference, parameter, W, x0, X0, U0, V0)

        return solver_mode, solve

    if solver_mode == "fddp":
        solver = partial(
            optimizers.fddp_mpc,
            cost,
            dynamics,
            hessian_approx,
            limited_memory,
        )

        def solve(reference, parameter, W, x0, X0, U0, V0):
            X, U, defects = solver(reference, parameter, W, x0, X0, U0)
            return X, U, defects

        return solver_mode, solve

    raise ValueError(f"Unsupported MPC solver_mode: {solver_mode}")


@partial(jax.jit, static_argnums=(0, 1, 2))
def _update_warm_start(n_joints, horizon, shift, u_ref, x0, X_prev, U_prev, X, U, V):
#come viene spiegato anche nel paper, quello che si va a fare è impostare un warm start per il prossimo passo di MPC
#andando a spostare di un passo la soluzione precednete del problema

    """Shift the solution for the next MPC step and extract the first command."""

    q_slice = slice(7, 7 + n_joints)
    dq_slice = slice(13 + n_joints, 13 + 2 * n_joints)
    u_fallback_idx = 1 if horizon > 1 else 0

    def shift_trajectory(trajectory):
        tail = jnp.repeat(trajectory[-1:], shift, axis=0)
        return jnp.concatenate([trajectory[shift:], tail], axis=0) #infatti in questo caso facciamo proprio uno shift dellla traiettoria

    def safe_update():
        return (
            shift_trajectory(U),
            shift_trajectory(X),
            shift_trajectory(V),
            U[0, :n_joints],
            X[0, q_slice],
            X[1, dq_slice],
        )

    def unsafe_update():
        return (
            jnp.tile(u_ref, (horizon, 1)),
            jnp.tile(x0, (horizon + 1, 1)),
            jnp.zeros_like(X_prev),
            U_prev[u_fallback_idx, :n_joints],
            X_prev[1, q_slice],
            X_prev[1, dq_slice],
        )

    valid_solution = jnp.logical_not(jnp.isnan(U[0, 0])) 
    return jax.lax.cond(valid_solution, safe_update, unsafe_update)



#una volta aggiornata la warm start, possiamo poi impostare il problema di mpc vero e proprio
class MPCWrapper:
    """Minimal MPC API built for `jit` and `vmap`.

    The public flow is:
    `data = wrapper.make_data()`
    `data, tau = wrapper.run(data, x0, command, contact)`

    The warm-start state always carries `V0`, even for direct solvers like FDDP.
    That keeps the pytree shape fixed and makes solver switching transparent to
    callers, batching, and JIT compilation.
    """

    def __init__(self, config, limited_memory=False):
        self.config = config
        self.mpc_frequency = config.mpc_frequency
        self.shift = int(1 / (config.dt * config.mpc_frequency)) 
        self.default_contact = jnp.zeros(config.n_contact)

        # andiamo a definire gli slice per qpos, qvel e foot, in modo tale da poterli usare successivamente
        self.qpos_slice = slice(0, 7 + config.n_joints) #7+23, 23 joints e 7 per la posizione e l'orientamento del robot. qundi i primi 30 elementi del nostro stato sono la posizione e l'orientamento del robot e la posizione dei joints
        self.qvel_slice = slice(self.qpos_slice.stop, self.qpos_slice.stop + 6 + config.n_joints) #da 30 fino a 59, 6 per la velocità e 23 per la velocità dei joints
        self.foot_slice = slice(
            self.qvel_slice.stop,
            self.qvel_slice.stop + 3 * config.n_contact,
        ) #per finire prendiamo la posizione dei contatti, ovvero 3*4=12

        self.model = mujoco.MjModel.from_xml_path(config.model_path) #carichiamo il modello del robot dal file xml che abbiamo definito in config_g1.py
        data = mujoco.MjData(self.model)
        mujoco.mj_fwdPosition(self.model, data)
        self.data = mujoco.MjData(self.model)
        self.mjx_model = mjx.put_model(self.model)
        robot_mass = data.qM[0]

        # andiamo a ricavare gli id dei contatti e dei body del robot, in modo tale da poterli usare successivamente
        self.contact_id = [ 
            mjx.name2id(self.mjx_model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in config.contact_frame
        ]
        self.body_id = [
            mjx.name2id(self.mjx_model, mujoco.mjtObj.mjOBJ_BODY, name)
            for name in config.body_name
        ]
        self.contact_id_mj = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in config.contact_frame
        ]


        self.cost = config.cost #ricaviamo il costo dal config, che è stato definito in config_g1.py
        self.hessian_approx = config.hessian_approx
        self.dynamics = config.dynamics( #recuperiamo poi la dinamica del nostro robot
            self.model,
            self.mjx_model,
            self.contact_id,
            self.body_id,
        )

        # The config owns the nominal state layout, including any extra states.
        self.initial_state = jnp.asarray(config.initial_state)

        self.initial_X0 = jnp.tile(self.initial_state, (config.N + 1, 1))
        self.initial_U0 = jnp.tile(config.u_ref, (config.N, 1))
        self.initial_V0 = jnp.zeros((config.N + 1, config.n))
        self.initial_liftoff = jnp.zeros(3 * config.n_contact)

        self.solver_mode, solve = build_solver_step(
            config,
            self.cost,
            self.dynamics,
            self.hessian_approx, #non faccio in questo caso l'approssimazoine hessiana, quindi passo None
            limited_memory,
        )
        self._solve = jax.jit(solve)

        reference_generator = getattr(config, "reference_generator", mpc_utils.reference_generator) #andiamo a ricavare il generatore di riferimento 
        clearance_speed = getattr(config, "clearance_speed", getattr(config, "clearence_speed", 0.2))
        self._ref_gen = jax.jit( #genera il riferimento
            partial(
                reference_generator,
                config.use_terrain_estimation,
                config.N,
                config.dt,
                config.n_joints,
                config.n_contact,
                robot_mass,
                foot0=config.p_legs0,
                q0=config.q0,
                clearence_speed=clearance_speed,
            )
        )
        self._timer_run = jax.jit(mpc_utils.timer_run)
        self._update_warm_start = partial( #genera la warm start
            _update_warm_start,
            config.n_joints,
            config.N,
            self.shift,
            config.u_ref,
        )

    def make_data(self): #dunque va a preparare la memoria per la risoluzione del problema di MPC
        """Allocate the pytree state used by the pure functional API."""

        return MPCData(
            dt=jnp.asarray(self.config.dt, dtype=jnp.float32),
            duty_factor=jnp.asarray(self.config.duty_factor, dtype=jnp.float32),
            step_freq=jnp.asarray(self.config.step_freq, dtype=jnp.float32),
            step_height=jnp.asarray(self.config.step_height, dtype=jnp.float32),
            contact_time=self.config.timer_t,
            liftoff=self.initial_liftoff,
            X0=self.initial_X0,
            U0=self.initial_U0,
            V0=self.initial_V0,
            W=self.config.W,
        )

    def control_output(self, x0, X, U, reference, parameter):
        del x0, X, reference, parameter
        return U[0, : self.config.n_joints]

    def _run_impl(self, data, x0, input, contact):
        _, contact_time = self._timer_run( #aggiorna la fase di gait, andando a calcolare il tempo di contatto dei piedi con il terreno, duty factor e step frequency, in base al tempo di contatto e alla frequenza di MPC
            data.duty_factor,
            data.step_freq,
            data.contact_time,
            1 / self.mpc_frequency,
        ) 

        reference, parameter, liftoff = self._ref_gen(
            duty_factor=data.duty_factor,
            step_freq=data.step_freq,
            step_height=data.step_height,
            t_timer=data.contact_time,
            x=x0,
            foot=x0[self.foot_slice],
            input=input,
            liftoff=data.liftoff,
            contact=contact,
        )

        # Reference generation and solver execution stay on the pure JAX path.
        X, U, V = self._solve(
            reference,
            parameter,
            data.W,
            x0,
            data.X0,
            data.U0,
            data.V0,
        )
        valid_solution = jnp.logical_not(jnp.isnan(U[0, 0]))  
        tau = jax.lax.cond(
            valid_solution,
            lambda _: self.control_output(x0, X, U, reference, parameter),#se la soluzione è valida usiamo quella calcolata
            lambda _: self.control_output(x0, data.X0, data.U0, reference, parameter),#altrimenti ritorniamo quella trovata precedentemente
            operand=None,
        )
        # Shift the solution so the next call starts from the previous optimum.
        U0, X0, V0, _, q, dq = self._update_warm_start(
            x0,
            data.X0,
            data.U0,
            X,
            U,
            V,
        ) # dalla soluzione trovata, facciamo un update dello stato iniziale in modo tale che esso parta dalla soluzione trovata precedentemente

        data = data.replace(
            X0=X0,
            U0=U0,
            V0=V0,
            contact_time=contact_time,
            liftoff=liftoff,
        )
        return data, tau, q, dq

    def run(self, data, x0, input, contact=None):
        """Run one MPC step and return the updated carry and torque command."""

        contact = self.default_contact if contact is None else jnp.asarray(contact)
        data, tau, _, _ = self._run_impl(data, x0, input, contact)
        return data, tau

    def reset(self, data, qpos, qvel, foot): 
        """Reset the warm start around the provided measured state."""

        # Start from the config initial_state so any extra state entries keep
        # their configured default value.
        initial_state = (
            self.initial_state
            .at[self.qpos_slice].set(jnp.ravel(qpos))
            .at[self.qvel_slice].set(jnp.ravel(qvel))
            .at[self.foot_slice].set(jnp.ravel(foot))
        )
        return data.replace(
            U0=self.initial_U0,
            X0=jnp.tile(initial_state, (self.config.N + 1, 1)),
            V0=self.initial_V0,
            contact_time=self.config.timer_t,
            liftoff=jnp.ravel(foot),
        )

    def foot_positions(self, qpos):
        """Return the flattened contact-point positions for the provided configuration."""

        self.data.qpos = qpos
        mujoco.mj_kinematics(self.model, self.data)
        return jnp.array([self.data.geom_xpos[idx] for idx in self.contact_id_mj]).flatten()




























    def runOffline(self, qpos, qvel, *, return_stats=False, verbose=True, max_iter=100):
        """Solve the fixed reference problem exposed by configs that define `reference`."""

        foot_op = self.foot_positions(qpos)
        x0 = (
            self.initial_state
            .at[self.qpos_slice].set(jnp.ravel(qpos))
            .at[self.qvel_slice].set(jnp.ravel(qvel))
            .at[self.foot_slice].set(foot_op)
        )
        reference, parameter = self.config.reference(
            self.config.N + 1,
            self.config.dt,
            self.config.n_joints,
            self.config.n_contact,
            self.config.p_legs0,
            self.config.q0,
        )

        W = self.config.W

        # Keep the offline warm start aligned with the nominal reference seed.
        # The old wrapper started from `initial_X0`, not from the measured feet.
        X0 = self.initial_X0.at[:, : 13 + self.config.n_joints].set(
            reference[:, : 13 + self.config.n_joints]
        )
        U0 = self.initial_U0
        V0 = self.initial_V0

        X0, U0, _, output, stats = offline_solver.run_offline_solve(
            self._solve,
            self.cost,
            self.dynamics,
            self.config.solver_mode,
            reference,
            parameter,
            W,
            x0,
            X0,
            U0,
            V0,
            max_iter=max_iter,
            verbose=verbose,
        )

        if return_stats:
            return X0, U0, reference, output, stats
        return X0, U0, reference, output
