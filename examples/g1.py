import argparse
import json
import os
import sys
from timeit import default_timer as timer

dir_path = os.path.dirname(os.path.realpath(__file__))
project_root = os.path.abspath(os.path.join(dir_path, "..", ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_enable_command_buffer=")

import jax
import jax.numpy as jnp
import mujoco
import mujoco.viewer
import numpy as np

import mpx.config.config_g1 as config
import mpx.utils.sim as sim_utils

jax.config.update("jax_compilation_cache_dir", "./jax_cache")
jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)


def _build_solve_fn(mpc):
    @jax.jit
    def solve_mpc(mpc_data, qpos, qvel, foot, command, contact):
        x0 = (
            mpc.initial_state
            .at[mpc.qpos_slice].set(qpos)
            .at[mpc.qvel_slice].set(qvel)
            .at[mpc.foot_slice].set(foot)
        )
        # Call run and return data + tau + U0 (warm-start contains previous solution)
        new_data, tau = mpc.run(mpc_data, x0, command, contact)
        return new_data, tau, mpc_data.U0  # Return U0 BEFORE update (current solution)

    return solve_mpc


def main(steps=500):
    model = mujoco.MjModel.from_xml_path(
        dir_path + "/../data/unitree_g1/scene.xml"
    )
    data = mujoco.MjData(model)
    sim_frequency = 500.0  
    model.opt.timestep = 1 / sim_frequency

    mpc = config.MPCWrapper(config, limited_memory=True)

    command_handle = sim_utils.KeyboardVelocityCommand(
        forward_step=0.1,  # Incremento normale (2 pressioni = 0.2 m/s, 5 pressioni = 0.5 m/s)
        forward_limits=(-2, 2),  # Max ±0.5 m/s (ragionevole per walking umanoide)
        yaw_step=0.2,  # Yaw normale per rotazioni più reattive
    )
    solve_mpc = _build_solve_fn(mpc)
    reset_mpc = jax.jit(mpc.reset)

    data.qpos = jnp.concatenate([config.p0, config.quat0, config.q0])
    mujoco.mj_step(model, data)

    foot = mpc.foot_positions(data.qpos.copy()) 
    mpc_data = reset_mpc(mpc.make_data(), data.qpos.copy(), data.qvel.copy(), foot)

    warm_command = jnp.asarray(command_handle.mpc_input(config.robot_height))
    warm_contact = jnp.zeros(config.n_contact)
    mpc_data, tau, _ = solve_mpc(  # Ignore U0 in warmup
        mpc_data,
        data.qpos.copy(),
        data.qvel.copy(),
        foot,
        warm_command,
        warm_contact,
    )
    tau.block_until_ready()
    mpc_data = reset_mpc(mpc_data, data.qpos.copy(), data.qvel.copy(), foot)

    period = int(sim_frequency / config.mpc_frequency)
    counter = 0
    tau = jnp.zeros(config.n_joints)

    # === FASE 3: DIAGNOSTIC LOGGING ===
    log_data = {
        'step': [],
        'pz': [], 'px': [], 'py': [],
        'quat': [],
        'vx': [], 'vy': [], 'vz': [],
        'omega_pitch': [],
        'tau_max': [],
        'tau_avg': [],
        'grf_total': [],
        # FASE A: Contact sensing
        'contact_real': [],    # Contatti reali da MuJoCo
        'contact_mpc': [],     # Contatti assunti dal MPC
        'grf_left': [],        # Somma GRF piede sinistro
        'grf_right': [],       # Somma GRF piede destro
        'grf_asymmetry': []    # |grf_left - grf_right|
    }

    def step_controller():
        nonlocal counter, tau, mpc_data

        qpos = data.qpos.copy()
        qvel = data.qvel.copy()
        if counter % period == 0:
            foot = mpc.foot_positions(qpos)
            command = jnp.asarray(command_handle.mpc_input(config.robot_height))

            # === FASE A: CONTACT SENSING ===
            # Leggi contatti reali da MuJoCo PRIMA del solve: il reference
            # generator li usa per gestire gli early contact.
            contact_active = np.zeros(config.n_contact)
            for i in range(data.ncon):
                contact_obj = data.contact[i]
                geom1_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact_obj.geom1)
                geom2_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact_obj.geom2)

                # Check se è un contatto piede-ground
                for j, frame in enumerate(config.contact_frame):
                    if frame in [geom1_name, geom2_name]:
                        contact_active[j] = 1.0
            contact = jnp.asarray(contact_active)

            # Gait scheduling: cadenza più alta e stance più corta ad alta velocità
            step_freq, duty_factor = config.gait_schedule(command)
            mpc_data = mpc_data.replace(step_freq=step_freq, duty_factor=duty_factor)

            start = timer()
            mpc_data, tau, U0 = solve_mpc(
                mpc_data,
                qpos,
                qvel,
                foot,
                command,
                contact,
            )
            tau.block_until_ready()
            stop = timer()

            tau = jnp.clip(tau, config.min_torque, config.max_torque)

            # Estrai GRF dalla soluzione MPC (U0 contiene la soluzione precedente)
            # U0 shape: (N, m) dove m = n_joints + 3*n_contact
            # GRF sono gli ultimi 3*n_contact elementi
            grf = U0[0, config.n_joints:]  # 3*n_contact valori GRF
            # === CONFIG 4 CONTATTI ===
            # grf_left = jnp.sum(jnp.abs(grf[0:6]))   # Somma |GRF| piede sinistro (0_left + 1_left)
            # grf_right = jnp.sum(jnp.abs(grf[6:12]))  # Somma |GRF| piede destro (0_right + 1_right)
            # === CONFIG 8 CONTATTI ===
            n_per_foot = config.n_contact // 2  # 4 contacts per foot
            grf_left = jnp.sum(jnp.abs(grf[0:3*n_per_foot]))           # Left foot: 0-3 (12 valori)
            grf_right = jnp.sum(jnp.abs(grf[3*n_per_foot:3*config.n_contact]))  # Right foot: 4-7 (12 valori)
            grf_asymmetry = jnp.abs(grf_left - grf_right)

            # === FASE 3: LOG STATO FISICO ===
            p = qpos[:3]
            quat = qpos[3:7]
            omega = qvel[3:6]

            # Pitch rate da velocità angolare (body frame Y-axis)
            omega_pitch = float(omega[1])

            log_data['step'].append(counter)
            log_data['pz'].append(float(p[2]))
            log_data['px'].append(float(p[0]))
            log_data['py'].append(float(p[1]))
            log_data['quat'].append([float(x) for x in quat])
            log_data['vx'].append(float(qvel[0]))
            log_data['vy'].append(float(qvel[1]))
            log_data['vz'].append(float(qvel[2]))
            log_data['omega_pitch'].append(omega_pitch)
            log_data['tau_max'].append(float(jnp.max(jnp.abs(tau))))
            log_data['tau_avg'].append(float(jnp.mean(jnp.abs(tau))))
            log_data['grf_total'].append(float(grf_left + grf_right))

            # FASE A: Log contact sensing e GRF
            log_data['contact_real'].append(contact_active.tolist())
            log_data['contact_mpc'].append(contact.tolist())
            log_data['grf_left'].append(float(grf_left))
            log_data['grf_right'].append(float(grf_right))
            log_data['grf_asymmetry'].append(float(grf_asymmetry))

            # Print diagnostico ogni 10 step MPC
            mpc_step = counter // period
            if mpc_step % 10 == 0:
                # FASE A: Mostra mismatch contatti (generico per 4 o 8 contatti)
                n_pf = config.n_contact // 2
                contact_mismatch = int(np.sum(contact_active)) != config.n_contact
                contact_str = "".join([str(int(c)) for c in contact_active])
                contact_str = f"[L:{contact_str[:n_pf]} R:{contact_str[n_pf:]}]"
                mismatch_flag = "⚠" if contact_mismatch else "✓"

                print(f"STEP {counter:3d}: pz={p[2]:.4f} px={p[0]:.4f} "
                      f"vx={qvel[0]:6.3f} wpitch={omega_pitch:7.3f} "
                      f"tau_max={jnp.max(jnp.abs(tau)):5.1f} | "
                      f"Contact {mismatch_flag} {contact_str} | "
                      f"GRF L/R: {grf_left:5.1f}/{grf_right:5.1f} N | "
                      f"MPC time: {1e3 * (stop - start):.2f} ms")
            else:
                print(f"MPC time: {1e3 * (stop - start):.2f} ms")

        data.ctrl = np.asarray(tau)
        mujoco.mj_step(model, data)
        counter += 1

    with mujoco.viewer.launch_passive(
        model,
        data,
        key_callback=command_handle.key_callback,
    ) as viewer:
        viewer.sync()
        while viewer.is_running():
            overlay_text = command_handle.consume_overlay_text()
            if overlay_text is not None:
                viewer.set_texts((None, None, *overlay_text))
            step_controller()
            viewer.sync()

    # === FASE 3: SAVE LOG ===
    log_file = 'g1_stance_log.json'
    with open(log_file, 'w') as f:
        json.dump(log_data, f, indent=2)

    # FASE A: Analisi contact mismatch
    # === CONFIG 4 CONTATTI ===
    # contact_real_count = [sum([c[i] for c in log_data['contact_real']]) for i in range(4)]
    # mismatch_samples = sum([1 for c in log_data['contact_real'] if sum(c) != 4])
    # === CONFIG 8 CONTATTI ===
    contact_real_count = [sum([c[i] for c in log_data['contact_real']]) for i in range(config.n_contact)]
    total_samples = len(log_data['step'])
    mismatch_samples = sum([1 for c in log_data['contact_real'] if sum(c) != config.n_contact])

    print(f"\n✓ Log salvato in {log_file} ({total_samples} campioni MPC)")
    print(f"\n=== METRICHE FISICHE ===")
    print(f"  omega_pitch ∈ [{min(log_data['omega_pitch']):.3f}, {max(log_data['omega_pitch']):.3f}] rad/s")
    print(f"  Torque: tau_max ∈ [{min(log_data['tau_max']):.1f}, {max(log_data['tau_max']):.1f}] Nm")
    print(f"  Drift: px ∈ [{min(log_data['px']):.3f}, {max(log_data['px']):.3f}] m")

    print(f"\n=== FASE A: CONTACT SENSING ===")
    print(f"  Contact mismatch: {mismatch_samples}/{total_samples} campioni ({100*mismatch_samples/total_samples:.1f}%)")
    print(f"  Contatti attivi per frame:")
    for i, frame in enumerate(config.contact_frame):
        percentage = 100 * contact_real_count[i] / total_samples
        print(f"    {frame:10s}: {int(contact_real_count[i]):3d}/{total_samples} ({percentage:5.1f}%)")

    print(f"\n  GRF Asymmetry: {np.mean(log_data['grf_asymmetry']):.1f} ± {np.std(log_data['grf_asymmetry']):.1f} N")
    print(f"  GRF Left:  {np.mean(log_data['grf_left']):.1f} ± {np.std(log_data['grf_left']):.1f} N")
    print(f"  GRF Right: {np.mean(log_data['grf_right']):.1f} ± {np.std(log_data['grf_right']):.1f} N")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=500)
    args = parser.parse_args()
    main(steps=args.steps)
