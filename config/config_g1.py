import os
from functools import partial

import jax
import jax.numpy as jnp

import mpx.utils.models as mpc_dyn_model
import mpx.utils.mpc_wrapper as base_mpc_wrapper
import mpx.utils.objectives as mpc_objectives

dir_path = os.path.dirname(os.path.realpath(__file__))
model_path = os.path.abspath(os.path.join(dir_path, "..")) + "/data/unitree_g1/g1.xml"

# === CONFIG 4 CONTATTI (diagonale, specchiata) ===
# I geom del piede destro nel g1.xml NON sono specchiati rispetto al sinistro:
# su entrambi i piedi 0/2 stanno a y=+0.02 e 1/3 a y=-0.02 (frame locale).
# La vecchia selezione [0_left, 2_left, 0_right, 2_right] prendeva il bordo
# esterno a sinistra ma quello interno a destra (supporto asimmetrico) e
# punti collineari per piede (zero braccio di leva in rollio nel modello MPC).
# Selezione diagonale: front-outer + rear-inner su entrambi i piedi.
contact_frame = ["0_left", "3_left", "1_right", "2_right"]

# # === CONFIG 8 CONTATTI (TEST - full foot) ===
# contact_frame = [
#     # Left foot (4 contacts):
#     "0_left",   # front outer
#     "1_left",   # front inner
#     "2_left",   # rear outer
#     "3_left",   # rear inner
#     # Right foot (4 contacts):
#     "0_right",  # front outer
#     "1_right",  # front inner
#     "2_right",  # rear outer
#     "3_right"   # rear inner
# ]

body_name = ["left_ankle_roll_link", "right_ankle_roll_link"]

dt = 0.02
N = 30  # 
mpc_frequency = 125 

# === CONFIG 4 CONTATTI - STANCE STATICO (funzionante - usa questo per stance) ===
# timer_t = jnp.array([0.0, 0.0, 0.0, 0.0])
# duty_factor = 1.0
# step_freq = 0.0

# === CONFIG 4 CONTATTI - WALKING ===
timer_t = jnp.array([0.5, 0.5, 0.0, 0.0])  # Left fase 0.5, Right fase 0.0
duty_factor = 0.7   # 70% stance, 30% swing 
step_freq = 1.2     # 1.2 Hz 
step_height = 0.08 

# === CONFIG 4 CONTATTI - WALKING (da testare dopo stance) ===
# timer_t = jnp.array([0.5, 0.5, 0.0, 0.0])  # Left 0.5, Right 0.0
# duty_factor = 0.75
# step_freq = 1.0
# step_height = 0.05
initial_height = 0.748
robot_height = 0.748


def gait_schedule(command):
    """Gait scheduling in funzione della velocità comandata.
speed = 1m/s, lungo x ed y
excess = 0.5
step_freq = 1.2 + 0.8·0.5 = 1.6 Hz
duty_factor = 0.7 - 0.15·0.5 = 0.625

fino a 0.4 non abbiamo eccesso
    """
    speed = jnp.linalg.norm(command[:2])
    excess = jnp.maximum(speed - 0.5, 0.0)
    scheduled_freq = jnp.clip(step_freq + 0.8 * excess, step_freq, 2.2) #clip del valore tra un range massimo ed uno minimo, in questo caso tra step_freq e 2.2
    scheduled_duty = jnp.clip(duty_factor - 0.15 * excess, 0.55, duty_factor)
    return scheduled_freq, scheduled_duty

p0 = jnp.array([0.0, 0.0, 0.748])  # FIX: Altezza ottimale per q0 bilanciato

quat0 = jnp.array([1.0, 0.0, 0.0, 0.0])
q0 = jnp.array([
    -0.150, 0.0, 0.0, 0.350, -0.175, 0.0,  # left leg: bacino indietro, ginocchia meno piegate
    -0.150, 0.0, 0.0, 0.350, -0.175, 0.0,  # right leg
    0.0,                                    # torso
    0.5, 0.25, 0.0, 0.5, 0.0,              # left arm
    0.5, -0.25, 0.0, 0.5, 0.0,             # right arm
])

#=== CONFIG 4 CONTATTI (diagonale, specchiata) ===
# Calcolati via FK con p0/quat0/q0 correnti (vedi contact_frame sopra).
p_legs0 = jnp.array([
     0.115651,  0.137871,  0.021095,  # 0_left  (front outer)
    -0.074290,  0.097871,  0.025845,  # 3_left  (rear inner)
     0.115651, -0.137871,  0.021095,  # 1_right (front outer)
    -0.074290, -0.097871,  0.025845,  # 2_right (rear inner)
])

# === CONFIG 8 CONTATTI (TEST - full foot) ===
# p_legs0 = jnp.array([
#      0.115651,  0.137871,  0.021095,  # 0_left
#      0.115651,  0.097871,  0.021095,  # 1_left
#     -0.074290,  0.137871,  0.025845,  # 2_left
#     -0.074290,  0.097871,  0.025845,  # 3_left
#      0.115651, -0.097871,  0.021095,  # 0_right
#      0.115651, -0.137871,  0.021095,  # 1_right
#     -0.074290, -0.097871,  0.025845,  # 2_right
#     -0.074290, -0.137871,  0.025845,  # 3_right
# ])

n_joints = 23   # 6 for each leg, 1 for torso, 5 for each arm
n_contact = len(contact_frame)
n = 13 + 2 * n_joints + 3 * n_contact
m = n_joints + 3 * n_contact
grf_as_state = False
u_ref = jnp.zeros(m)

Qp = jnp.diag(jnp.array([0.0, 0.0, 1e4]))
Qrot = jnp.diag(jnp.array([1.0, 1.0, 0.0])) * 1e3
Qq = jnp.diag(jnp.array([
    4e0, 4e0, 4e0, 4e0, 4e0, 4e0,  # 6 for left leg
    4e0, 4e0, 4e0, 4e0, 4e0, 4e0,  # 6 for right leg
    4e1,                            # 1 for torso
    4e1, 4e1, 4e1, 4e1, 4e1,        # 5 for left arm
    4e1, 4e1, 4e1, 4e1, 4e1,        # 5 for right arm
]))
Qdp = jnp.diag(jnp.array([1.0, 1.0, 1.0])) * 1e3 #velocità della floating base
Qomega = jnp.diag(jnp.array([1.0, 1.0, 1.0])) * 1e2
Qdq = jnp.diag(jnp.ones(n_joints)) * 1e0
Qleg = jnp.diag(jnp.tile(jnp.array([1e5, 1e5, 1e5]), n_contact))  # FIX: Match H1 kinodynamic (era [1e5,1e3,1e5])
Qdq_cmd = jnp.diag(jnp.ones(n_joints)) * 1e-2
Qgrf = jnp.diag(jnp.ones(3 * n_contact)) * 1e-3
W = jax.scipy.linalg.block_diag(Qp, Qrot, Qq, Qdp, Qomega, Qdq, Qleg, Qdq_cmd, Qgrf)

use_terrain_estimation = False
initial_state = jnp.concatenate([p0, quat0, q0, jnp.zeros(6 + n_joints), p_legs0])



joint_kp = jnp.array([
    150.0, 150.0, 150.0, 150.0, 45.0, 45.0, # left leg (scaled from H1: 200*0.745≈150, ankle: 60*0.745≈45)
    150.0, 150.0, 150.0, 150.0, 45.0, 45.0, # right leg
    150.0,                                   # torso (scaled from H1: 200*0.745≈150)
    45.0, 45.0, 45.0, 45.0, 45.0,           # left arm (scaled from H1: 60*0.745≈45)
    45.0, 45.0, 45.0, 45.0, 45.0,           # right arm
])

joint_kd = jnp.array([
    4.0, 4.0, 4.0, 4.0, 1.1, 1.1,          # left leg (scaled from H1: 5.0*0.745≈4.0, ankle: 1.5*0.745≈1.1)
    4.0, 4.0, 4.0, 4.0, 1.1, 1.1,          # right leg
    4.0,                                     # torso (scaled from H1: 5.0*0.745≈4.0)
    1.1, 1.1, 1.1, 1.1, 1.1,               # left arm (scaled from H1: 1.5*0.745≈1.1)
    1.1, 1.1, 1.1, 1.1, 1.1,               # right arm
])

# joint_kp = jnp.array([
#     10.0, 10.0, 10.0, 25.0, 10.0, 10.0, # left leg (5x aumento)
#     10.0, 10.0, 10.0, 25.0, 10.0, 10.0, # right leg
#     10.0,                                 # torso (5x)
#     5.0, 5.0, 5.0, 5.0, 5.0,            # left arm (5x - più rigidi per ridurre swing indietro)
#     5.0, 5.0, 5.0, 5.0, 5.0,            # right arm
# ])

# joint_kd = jnp.array([
#     1.0, 1.0, 1.0, 2.5, 0.5, 0.5,       # left leg (5x aumento)
#     1.0, 1.0, 1.0, 2.5, 0.5, 0.5,       # right leg
#     1.0,                                  # torso (5x)
#     0.25, 0.25, 0.25, 0.25, 0.25,       # left arm (5x - migliore damping)
#     0.25, 0.25, 0.25, 0.25, 0.25,       # right arm
# ])


torque_limits = jnp.array([
    88.0, 88.0, 88.0, 139.0, 40.0, 40.0,  # 6 for left leg (from g1.xml ctrlrange)
    88.0, 88.0, 88.0, 139.0, 40.0, 40.0,  # 6 for right leg
    88.0,                                  # 1 for torso
    20.0, 20.0, 20.0, 20.0, 20.0,          # 5 for left arm
    20.0, 20.0, 20.0, 20.0, 20.0,          # 5 for right arm
])

cost = partial(mpc_objectives.h1_kinodynamic_obj, n_joints, n_contact, N)
hessian_approx = None


def dynamics(model, mjx_model, contact_id, body_id):
    return partial(
        mpc_dyn_model.h1_kinodynamic_dynamics,
        model,
        mjx_model,
        contact_id,
        body_id,
        n_joints,
        dt,
    )


class MPCWrapper(base_mpc_wrapper.MPCWrapper):
    def __init__(self, config, limited_memory=False):
        super().__init__(config, limited_memory=limited_memory)
        self._torque_output = jax.jit( #in config dunque vengono calcolati gli ouptut dopo aver seuigto il solver, in modalità limited memory dunque non su gpu
            partial(
                mpc_dyn_model.h1_kinodynamic_torques,
                self.model,
                self.mjx_model,
                self.contact_id,
                self.body_id,
                n_joints,
                dt,
                joint_kp,
                joint_kd,
            )
        )

    def control_output(self, x0, X, U, reference, parameter):
        return self._torque_output(x0, X, U, reference, parameter)


solver_mode = "primal_dual"

max_torque = torque_limits
min_torque = -torque_limits
