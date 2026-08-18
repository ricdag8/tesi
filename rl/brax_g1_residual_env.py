from __future__ import annotations

import os

import jax
import jax.numpy as jnp
import mujoco
from mujoco import mjx

import mpx.config.config_g1 as g1_config
from mpx.rl.brax_contacts import named_contact_state, non_floor_collision
from mpx.rl.brax_rewards import PaperLikeRewardConfig, compute_paper_like_reward_jax
from mpx.rl.residual_blending import (
    DEFAULT_G1_LEG_JOINT_IDS,
    blend_torques,
    residual_to_torque,
)
from mpx.rl.residual_obs_jax import build_residual_observation_jax

try:
    from brax.envs.base import Env, State

    _BRAX_IMPORT_ERROR = None
except ImportError as exc:  # pragma: no cover - exercised only without brax.
    Env = object
    State = None
    _BRAX_IMPORT_ERROR = exc


def _scene_path() -> str:
    return os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "data", "unitree_g1", "scene.xml")
    )


class G1ResidualBraxEnv(Env):
    """Brax-compatible residual-MPC environment for Unitree G1.

    One Brax step is one MPC decision. The action is a residual joint-position
    offset for the leg joints; the environment maps it to residual torques and
    blends it with the MPC torque before stepping MJX.
    """

    def __init__( #qui andiamo a definire tutte le quantità che riguardano l'ambiente di simulazione
        self,
        *,
        config=g1_config,#viene integrato il file di configurazione del robot
        lambda_residual: float = 0.1,#quanto peso dare al residuale rispetto al MPC, secondo la regola di blending: tau_total = clip(tau_mpc + lambda*tau_residual)
        action_clip: float = 0.5, #clip dell'azione
        sim_frequency: float = 500.0, #frequenza di simulazione
        episode_length: int = 1000,#lunghezza dell'episodio
        include_tau_mpc_obs: bool = False,#includere l'osservazione del torque MPC
        command_x_range=(-0.5, 1.5),
        command_y_range=(-0.3, 0.3),
        command_yaw_range=(-0.8, 0.8),
        fixed_command=None,
        reset_noise_scale: float = 0.01,
        contact_dist_threshold: float = 0.0,
        reward_config: PaperLikeRewardConfig = PaperLikeRewardConfig(),
        limited_memory: bool = True,
    ):
        if _BRAX_IMPORT_ERROR is not None:
            raise ImportError(
                "Brax is required for G1ResidualBraxEnv. Install it with `pip install brax`."
            ) from _BRAX_IMPORT_ERROR
        #successivamente andiamo a definire tutte le variabili di istanza dell'ambiente di simulazione
        self.config = config
        self.lambda_residual = float(lambda_residual)
        self.action_clip = float(action_clip)
        self.sim_frequency = float(sim_frequency)#frequenza di simulaziond (500Hz)
        self.sim_dt = 1.0 / self.sim_frequency #passo di simulazione
        self.control_dt = 1.0 / self.config.mpc_frequency
        self.period = max(1, int(self.sim_frequency / self.config.mpc_frequency))
        self.episode_length = int(episode_length)
        self.include_tau_mpc_obs = bool(include_tau_mpc_obs)
        self.reset_noise_scale = float(reset_noise_scale) #rumore applicato allo stato iniziale del robot
        self.contact_dist_threshold = float(contact_dist_threshold)
        self.reward_config = reward_config #definzione della funzione di reward
        self._backend = "mjx"

        self.leg_joint_ids = jnp.asarray(DEFAULT_G1_LEG_JOINT_IDS, dtype=jnp.int32) #andiamo a definire quali sono gli id dei giunti delle gambe del robot che la policy deve controllare
        self._action_size = int(self.leg_joint_ids.shape[0])
        self._observation_size = (
            3                              # velocità lineare base
            + 3                            # velocità angolare base
            + 3                            # gravità
            + self.config.n_joints         # posizioni articolari: 23
            + self.config.n_joints         # velocità articolari: 23
            + 7                            # comando MPC
            + self.config.n_contact        # contatti reali: 4
            + self.config.n_contact        # fasi del gait: 4
            + self._action_size            # azione precedente: 12
            + (self.config.n_joints if self.include_tau_mpc_obs else 0)
        )


        #queste sono le velocità che vengono date in simulazione al robot, abbiamo dunque un ragne di valori che vengono campionati ogni volta 
        self.command_low = jnp.array(#andiamo a definire un range di valori per il valore della velocità di comando del robot, che sarà randomizzata ad ogni reset
            [command_x_range[0], command_y_range[0], command_yaw_range[0]],
            dtype=jnp.float32,
        )
        self.command_high = jnp.array(
            [command_x_range[1], command_y_range[1], command_yaw_range[1]],
            dtype=jnp.float32,
        )
        self.fixed_command = None if fixed_command is None else self._as_command7(fixed_command)

        #CREAZIONE INIZIALE DEL MODELLO DI SIMULAZIONE MJX  
        self.model = mujoco.MjModel.from_xml_path(_scene_path()) #caricamento del modello di simulazione in MJX
        self.model.opt.timestep = self.sim_dt
        self.data0 = mujoco.MjData(self.model)
        self.data0.qpos[:] = jnp.concatenate([self.config.p0, self.config.quat0, self.config.q0])  #definiamo la posizione iniziale
        self.data0.qvel[:] = 0.0#velocità iniziale
        self.data0.ctrl[:] = 0.0#controllo iniziale
        mujoco.mj_forward(self.model, self.data0)

        #convertiamo il modello per fare la simulazione con MJX
        self.sys = mjx.put_model(self.model)
        self.data_template = mjx.put_data(self.model, self.data0)
        self.contact_geom_ids = jnp.asarray(
            [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)#trsformiamo i nomi dei frame di contatto in id numerici in modo tale che siano compatibili con la simulazione
                for name in self.config.contact_frame
            ],
            dtype=jnp.int32,
        )
        floor_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.floor_geom_id = int(floor_id if floor_id >= 0 else 0)

        self.mpc = self.config.MPCWrapper(self.config, limited_memory=limited_memory)#configuriamo l'MPC con i parametri definiti nel file di configurazione
        self.mpc_data0 = self.mpc.make_data()#andiamo a definire lo stato iniziale del controllore mpc
        self._reset_mpc = jax.jit(self.mpc.reset)#definiamo anche la funzione di reset dell'MPC
        self._solve_mpc = jax.jit(self.mpc.run)#e la funzione per fare il solve


        # Velocity-dependent gait scheduling (optional in the config). Applied
        # in both reset() and step() so the mpc_data leaves keep identical
        # avals across the Brax scan carry.
        self._gait_schedule = getattr(self.config, "gait_schedule", None)

#il gait shcedule è una funzione opzionale che può essere definita nel file di configurazione del robot, e serve per modificare la frequenza del passo e il duty factor in base al comando di velocità dato al robot. 
# Se non è definita, l'MPC userà i valori di default definiti nel file di configurazione.
    def _apply_gait_schedule(self, mpc_data, command):#
        if self._gait_schedule is None:
            return mpc_data
        step_freq, duty_factor = self._gait_schedule(command)
        return mpc_data.replace(step_freq=step_freq, duty_factor=duty_factor)

    @property
    def action_size(self) -> int:
        return self._action_size

    @property
    def observation_size(self) -> int:
        return self._observation_size

    @property
    def dt(self) -> float:
        return self.control_dt

    @property
    def backend(self) -> str:
        return self._backend

#questo rappresenta l'inizio di un episodio
    def reset(self, rng: jnp.ndarray) -> State:
        """Reset one environment instance.

        Brax will vmap this function over many RNG keys during training.
        """

        rng, q_key, dq_key, command_key = jax.random.split(rng, 4) #andiamo a generare 4 chiavi random per la generazione di rumore nella posizione iniziale, velocità iniziale e comando random
        qpos = self._initial_qpos(q_key)
        qvel = self._initial_qvel(dq_key)
        data = self._make_data(qpos, qvel, jnp.zeros(self.config.n_joints))#make data permette di calcolare la cinematica per ottenere le posizioni dei piedi e la velocità del robot, dato lo stato iniziale qpos e qvel
        foot = self._foot_positions(data)#estraiamo le posizioni dei piedi del robot
        

        mpc_data = self._reset_mpc(self.mpc_data0, data.qpos, data.qvel, foot)#inizializza la memoria dell'mpc con lo stato iniziale del robot e le posizioni dei piedi
        command = self._sample_command(command_key)#il primo comando che andiamo a dare al robot è randomizzato, ma successivamente sarà modificato 
        mpc_data = self._apply_gait_schedule(mpc_data, command)

        action0 = jnp.zeros(self.action_size, dtype=jnp.float32)#l'azione iniziale è un array di zeri, quindi il robot non fa nulla, dato che la includiamo nello stato inizialmente è nulla
        tau0 = jnp.zeros(self.config.n_joints, dtype=jnp.float32)#e lo è anche il torque
        contact = self._contact_state(data)#rileviamo se ci sono contatti o meno
        obs = self._build_obs(#creiamo l'osseravzione iniziale
            data=data, #qpos,qvel,
            command=command,
            contact=contact,
            gait_phase=mpc_data.contact_time,
            previous_action=action0,
            tau_mpc=tau0,
        )

        info = {
            "mpc_data": mpc_data,
            "command": command,
            "previous_action": action0,
            "previous_previous_action": action0,
            "tau_mpc": tau0,
            "tau_residual": tau0,
            "tau_total": tau0,
            "contact": contact,
            "step_count": jnp.zeros((), dtype=jnp.int32),
            "time_out": jnp.zeros((), dtype=jnp.float32),
        }
        return State(
            pipeline_state=data,
            obs=obs,
            reward=jnp.zeros((), dtype=jnp.float32),
            done=jnp.zeros((), dtype=jnp.float32),
            metrics=self._zero_metrics(),
            info=info,
        )

    def step(self, state: State, action: jnp.ndarray) -> State:
        """Advance one residual-MPC control interval."""
        #la simulazione viene avanzata di un passo
        action = jnp.clip(jnp.asarray(action, dtype=jnp.float32), -self.action_clip, self.action_clip)
        command = state.info["command"] #durante lo step, manteniamo lo stesso comando
        fresh_episode = state.info.get("steps", jnp.ones((), dtype=jnp.int32)) == 0
        #fresh_episode vale True se il wrapper Brax indica che siamo al primo passo di un nuovo episodio

#reset_mpc_data serve a eliminare la vecchia warm start quando comincia un nuovo episodio
        reset_mpc_data = self._reset_mpc(
            self.mpc_data0,
            state.pipeline_state.qpos,
            state.pipeline_state.qvel,
            self._foot_positions(state.pipeline_state),
        )


# reset_mpc_data: memoria MPC appena inizializzata;
# carried_mpc_data: memoria proveniente dal precedente step
        reset_mpc_data = self._apply_gait_schedule(reset_mpc_data, command)
        carried_mpc_data = self._apply_gait_schedule(state.info["mpc_data"], command)
        mpc_carry = jax.lax.cond(
            fresh_episode,
            lambda _: reset_mpc_data,
            lambda _: carried_mpc_data,
            operand=None,
        )

#equivalente a:
#        if fresh_episode:
#            mpc_carry = reset_mpc_data
#        else:
#            mpc_carry = carried_mpc_data

# Primo step dell’episodio
#     → MPC reinizializzato

# Step successivi
#     → soluzione precedente riutilizzata come warm start


        zero_action = jnp.zeros_like(action)
        previous_action = jnp.where(fresh_episode, zero_action, state.info["previous_action"])
        previous_previous_action = jnp.where(
            fresh_episode,
            zero_action,
            state.info["previous_previous_action"],
        )

        contact_before = self._contact_state(state.pipeline_state)
        x0 = self._mpc_state(state.pipeline_state)#andiamo a costruire lo stato dell'mpc
        mpc_data, tau_mpc_raw = self._solve_mpc(
            mpc_carry,#memoria del solver e warm start
            x0,
            command,
            contact_before,#contiene i contatti fisici rilevati in MJX per i quattro contact point
        )
        tau_mpc = jnp.clip(tau_mpc_raw, self.config.min_torque, self.config.max_torque)
        tau_residual = residual_to_torque(
            action,
            state.pipeline_state.qpos[7:],
            state.pipeline_state.qvel[6:],
            self.config.q0,
            self.config.joint_kp,
            self.config.joint_kd,
            self.leg_joint_ids,
        )
        tau_total = blend_torques(
            tau_mpc,
            tau_residual,
            self.lambda_residual,
            torque_limits=self.config.torque_limits,
        )

        def sim_step(data, _):
            data = data.replace(ctrl=tau_total)
            return mjx.step(self.sys, data), None

        data, _ = jax.lax.scan(sim_step, state.pipeline_state, xs=None, length=self.period)
        contact_after = self._contact_state(data)
        previous_step_count = jnp.where(
            fresh_episode,
            jnp.zeros_like(state.info["step_count"]),
            state.info["step_count"],
        )
        step_count = previous_step_count + 1
        timeout = step_count >= self.episode_length
        self_collision = non_floor_collision(
            data,
            self.floor_geom_id,
            dist_threshold=self.contact_dist_threshold,
        )

        reward, metrics, done_bool = compute_paper_like_reward_jax(
            data.qpos,
            data.qvel,
            command,
            tau_total,
            tau_residual,
            action,
            previous_action,
            previous_previous_action,
            self.config.q0,
            control_dt=self.control_dt,
            self_collision=self_collision,
            timeout=timeout,
            config=self.reward_config,
        )
        obs = self._build_obs(
            data=data,
            command=command,
            contact=contact_after,
            gait_phase=mpc_data.contact_time,
            previous_action=action,
            tau_mpc=tau_mpc,
        )
        metrics.update(
            contact_count=jnp.sum(contact_after),
            tau_mpc_norm=jnp.linalg.norm(tau_mpc),
            tau_residual_norm=jnp.linalg.norm(tau_residual),
            tau_total_norm=jnp.linalg.norm(tau_total),
            residual_to_mpc_ratio=jnp.linalg.norm(tau_residual)
            / (jnp.linalg.norm(tau_mpc) + 1.0e-6),
        )
        # Brax wrappers add fields such as `steps`, `truncation`,
        # `episode_metrics`, `first_pipeline_state`, and sometimes a `reward`
        # metric. Preserve those keys so `jax.lax.scan` sees the same pytree
        # structure on input and output.
        metrics_out = dict(state.metrics)
        metrics_out.update(metrics)
        info_out = dict(state.info)
        info_out.update({
            "mpc_data": mpc_data,
            "command": command,
            "previous_action": action,
            "previous_previous_action": previous_action,
            "tau_mpc": tau_mpc,
            "tau_residual": tau_residual,
            "tau_total": tau_total,
            "contact": contact_after,
            "step_count": step_count,
            "time_out": timeout.astype(jnp.float32),
        })
        return state.replace(
            pipeline_state=data,
            obs=obs,
            reward=reward,
            done=done_bool.astype(jnp.float32),
            metrics=metrics_out,
            info=info_out,
        )

    def _initial_qpos(self, rng):
        qpos = jnp.concatenate([self.config.p0, self.config.quat0, self.config.q0])
        noise = jax.random.uniform(
            rng,
            (self.config.n_joints,),
            minval=-self.reset_noise_scale,
            maxval=self.reset_noise_scale,
        )
        return qpos.at[7:].add(noise)

    def _initial_qvel(self, rng):
        return jax.random.uniform(
            rng,
            (6 + self.config.n_joints,),
            minval=-self.reset_noise_scale,
            maxval=self.reset_noise_scale,
        )

    def _make_data(self, qpos, qvel, ctrl):
        data = self.data_template.replace(qpos=qpos, qvel=qvel, ctrl=ctrl)
        return mjx.forward(self.sys, data)

    def _sample_command(self, rng):
        if self.fixed_command is not None:
            return self.fixed_command
        command3 = jax.random.uniform(rng, (3,), minval=self.command_low, maxval=self.command_high)
        return self._as_command7(command3)

    def _as_command7(self, command):
        command = jnp.asarray(command, dtype=jnp.float32).reshape(-1)
        if command.shape[0] == 7:
            return command
        if command.shape[0] != 3:
            raise ValueError("Command must be [vx, vy, yaw_rate] or the 7D MPC command.")
        return jnp.array(
            [
                command[0],
                command[1],
                0.0,
                0.0,
                0.0,
                command[2],
                self.config.robot_height,
            ],
            dtype=jnp.float32,
        )

    def _contact_state(self, data):
        return named_contact_state(
            data,
            self.contact_geom_ids,
            dist_threshold=self.contact_dist_threshold,
        )

    def _foot_positions(self, data):
        return jnp.ravel(data.geom_xpos[self.contact_geom_ids])

    def _mpc_state(self, data):
        return (
            self.mpc.initial_state.at[self.mpc.qpos_slice]
            .set(data.qpos)
            .at[self.mpc.qvel_slice]
            .set(data.qvel)
            .at[self.mpc.foot_slice]
            .set(self._foot_positions(data))
        )

    def _build_obs(self, *, data, command, contact, gait_phase, previous_action, tau_mpc):
        return build_residual_observation_jax(
            data.qpos,
            data.qvel,
            command,
            contact=contact,
            gait_phase=gait_phase,
            previous_action=previous_action,
            tau_mpc=tau_mpc,
            include_tau_mpc=self.include_tau_mpc_obs,
        )

    def _zero_metrics(self):
        zero = jnp.zeros((), dtype=jnp.float32)
        return {
            "reward_total": zero,
            "tracking_lin_vel": zero,
            "tracking_ang_vel": zero,
            "orientation": zero,
            "height": zero,
            "joint_regularization": zero,
            "torques": zero,
            "residual_torques": zero,
            "residual_action": zero,
            "action_rate": zero,
            "action_accel": zero,
            "self_collision": zero,
            "termination": zero,
            "lin_vel_error": zero,
            "yaw_rate_error": zero,
            "height_error": zero,
            "roll": zero,
            "pitch": zero,
            "base_height": zero,
            "timeout": zero,
            "contact_count": zero,
            "tau_mpc_norm": zero,
            "tau_residual_norm": zero,
            "tau_total_norm": zero,
            "residual_to_mpc_ratio": zero,
        }
