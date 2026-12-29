"""MJX quadruped locomotion environment (Brax PPO compatible).
v2: flat ground, velocity-command tracking, with foot air-time and slip terms
so the policy learns to step rather than shuffle."""
import jax
import jax.numpy as jp
import mujoco
from brax import math
from brax.envs.base import PipelineEnv, State
from brax.io import mjcf

XML_PATH = "mujoco_menagerie/unitree_go2/scene_mjx.xml"
FOOT_GEOMS = ("FL", "FR", "RL", "RR")
RIDER_JOINTS = ("rider_pitch", "rider_roll")


class QuadrupedEnv(PipelineEnv):
    def __init__(self, xml_path=XML_PATH, ctrl_dt=0.02, action_scale=0.3,
                 observe_rider=True, **kwargs):
        mj_model = mujoco.MjModel.from_xml_path(xml_path)
        mj_model.opt.iterations = 4
        mj_model.opt.ls_iterations = 8
        sys = mjcf.load_model(mj_model)
        n_frames = int(round(ctrl_dt / sys.opt.timestep))
        super().__init__(sys=sys, backend="mjx", n_frames=n_frames, **kwargs)

        self._action_scale = action_scale
        self._init_q = jp.array(mj_model.keyframe("home").qpos)
        self._lowers = jp.array(mj_model.actuator_ctrlrange[:, 0])
        self._uppers = jp.array(mj_model.actuator_ctrlrange[:, 1])
        self._nu = mj_model.nu

        ids = [mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in FOOT_GEOMS]
        assert all(i >= 0 for i in ids), f"foot geoms not found: {FOOT_GEOMS}"
        self._foot_ids = jp.array(ids)
        self._contact_z = float(mj_model.geom_size[ids[0], 0]) + 0.005

        # normalise the torque penalty by each actuator's own limit, so the
        # reward scale does not change with robot size or leg length
        fr = mj_model.actuator_forcerange[:, 1]
        fr = jp.where(jp.array(mj_model.actuator_forcelimited.astype(bool)),
                      jp.array(fr), jp.ones(self._nu) * 100.0)
        self._tau_max = jp.maximum(fr, 1e-6)

        # index the actuated leg joints explicitly: the rider adds joints, so
        # slicing qpos[7:] is no longer safe
        jids = [int(mj_model.actuator_trnid[i, 0]) for i in range(self._nu)]
        self._q_idx = jp.array([mj_model.jnt_qposadr[j] for j in jids])
        self._v_idx = jp.array([mj_model.jnt_dofadr[j] for j in jids])

        rid = [mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, n)
               for n in RIDER_JOINTS]
        self._has_rider = all(i >= 0 for i in rid)
        self._observe_rider = observe_rider and self._has_rider
        if self._has_rider:
            self._rider_q = jp.array([mj_model.jnt_qposadr[j] for j in rid])
            self._rider_v = jp.array([mj_model.jnt_dofadr[j] for j in rid])
            self._rider_tau = 0.04 * float(mj_model.jnt_stiffness[rid[0]])
            self._rider_decay = 0.98
        else:
            self._rider_tau = 0.0
        self._default_pose = self._init_q[self._q_idx]

        self._w = dict(
            track_lin=1.5, track_ang=0.8, lin_z=-2.0, ang_xy=-0.05,
            orient=-5.0, torque=-0.2, act_rate=-0.01, joint_limit=-1.0,
            air_time=1.0, slip=-0.1, stand_still=-0.5,
            alive=0.2, termination=-1.0,
        )
        self._sigma = 0.25
        self._min_height = 0.18
        self._air_target = 0.12

    def sample_command(self, rng):
        k1, k2, k3 = jax.random.split(rng, 3)
        return jp.array([
            jax.random.uniform(k1, minval=-0.6, maxval=1.0),
            jax.random.uniform(k2, minval=-0.5, maxval=0.5),
            jax.random.uniform(k3, minval=-0.7, maxval=0.7),
        ])

    def _feet(self, ps):
        pos = ps.geom_xpos[self._foot_ids]
        return pos, pos[:, 2] < self._contact_z

    def reset(self, rng):
        rng, k_cmd, k_q, k_v, k_r = jax.random.split(rng, 5)
        qpos = self._init_q.at[self._q_idx].add(
            jax.random.uniform(k_q, (self._nu,), minval=-0.05, maxval=0.05))
        if self._has_rider:
            qpos = qpos.at[self._rider_q].set(
                jax.random.uniform(k_r, (2,), minval=-0.12, maxval=0.12))
        qvel = jax.random.uniform(k_v, (self.sys.nv,), minval=-0.05, maxval=0.05)
        ps = self.pipeline_init(qpos, qvel)
        foot_pos, contact = self._feet(ps)
        info = {"rng": rng, "command": self.sample_command(k_cmd),
                "last_act": jp.zeros(self._nu), "last_contact": contact,
                "feet_air_time": jp.zeros(4), "last_foot_pos": foot_pos,
                "rider_tau": jp.zeros(2), "step": 0}
        metrics = {k: jp.zeros(()) for k in self._w}
        return State(ps, self._obs(ps, info), jp.zeros(()), jp.zeros(()), metrics, info)

    def step(self, state, action):
        target = jp.clip(self._default_pose + action * self._action_scale,
                         self._lowers, self._uppers)
        # the rider is an active, shifting mass: a slow random-walk torque on
        # the saddle joints, so the policy must reject a moving load
        rng = state.info["rng"]
        if self._has_rider:
            rng, k_r = jax.random.split(rng)
            rider_tau = (state.info["rider_tau"] * self._rider_decay
                         + jax.random.normal(k_r, (2,)) * self._rider_tau
                         * (1.0 - self._rider_decay) * 8.0)
            qfrc = jp.zeros(self.sys.nv).at[self._rider_v].set(rider_tau)
            ps_in = state.pipeline_state.replace(qfrc_applied=qfrc)
        else:
            rider_tau = state.info["rider_tau"]
            ps_in = state.pipeline_state
        ps = self.pipeline_step(ps_in, target)

        inv = math.quat_inv(ps.x.rot[0])
        lin_b = math.rotate(ps.xd.vel[0], inv)
        ang_b = math.rotate(ps.xd.ang[0], inv)
        up = math.rotate(jp.array([0.0, 0.0, 1.0]), inv)
        cmd = state.info["command"]
        moving = (jp.linalg.norm(cmd[:2]) > 0.05).astype(jp.float32)

        foot_pos, contact = self._feet(ps)
        contact_filt = jp.logical_or(contact, state.info["last_contact"])
        first_contact = ((state.info["feet_air_time"] > 0.0) & contact_filt).astype(jp.float32)
        air_time = state.info["feet_air_time"] + self.dt
        foot_vel = (foot_pos - state.info["last_foot_pos"]) / self.dt

        r = {}
        r["track_lin"] = self._w["track_lin"] * jp.exp(
            -jp.sum(jp.square(cmd[:2] - lin_b[:2])) / self._sigma)
        r["track_ang"] = self._w["track_ang"] * jp.exp(
            -jp.square(cmd[2] - ang_b[2]) / self._sigma)
        r["lin_z"] = self._w["lin_z"] * jp.square(lin_b[2])
        r["ang_xy"] = self._w["ang_xy"] * jp.sum(jp.square(ang_b[:2]))
        r["orient"] = self._w["orient"] * jp.sum(jp.square(up[:2]))
        r["torque"] = self._w["torque"] * jp.mean(
            jp.square(ps.qfrc_actuator[self._v_idx] / self._tau_max))
        r["act_rate"] = self._w["act_rate"] * jp.sum(
            jp.square(action - state.info["last_act"]))
        q = ps.q[self._q_idx]
        r["joint_limit"] = self._w["joint_limit"] * jp.sum(
            jp.clip(self._lowers - q, 0, None) + jp.clip(q - self._uppers, 0, None))
        r["air_time"] = self._w["air_time"] * moving * jp.sum(
            (air_time - self._air_target) * first_contact)
        r["slip"] = self._w["slip"] * jp.sum(
            jp.sum(jp.square(foot_vel[:, :2]), axis=1) * contact.astype(jp.float32))
        r["stand_still"] = self._w["stand_still"] * (1.0 - moving) * jp.sum(
            jp.abs(q - self._default_pose))
        r["alive"] = self._w["alive"] * jp.ones(())

        done = jp.where((ps.x.pos[0, 2] < self._min_height) | (up[2] < 0.3), 1.0, 0.0)
        r["termination"] = self._w["termination"] * done
        reward = jp.clip(sum(r.values()), -10.0, 10.0)

        info = dict(state.info)
        info["rng"] = rng
        info["rider_tau"] = rider_tau
        info["last_act"] = action
        info["last_contact"] = contact
        info["feet_air_time"] = air_time * (1.0 - contact_filt.astype(jp.float32))
        info["last_foot_pos"] = foot_pos
        info["step"] = state.info["step"] + 1

        metrics = dict(state.metrics)
        metrics.update(r)
        return state.replace(pipeline_state=ps, obs=self._obs(ps, info),
                             reward=reward, done=done, metrics=metrics, info=info)

    def _obs(self, ps, info):
        inv = math.quat_inv(ps.x.rot[0])
        parts = [
            math.rotate(ps.xd.vel[0], inv) * 2.0,
            math.rotate(ps.xd.ang[0], inv) * 0.25,
            math.rotate(jp.array([0.0, 0.0, -1.0]), inv),
            info["command"],
            ps.q[self._q_idx] - self._default_pose,
            ps.qd[self._v_idx] * 0.05,
            info["last_act"],
        ]
        if self._observe_rider:
            # proxy for seat load cells: how the rider leans, and how fast
            parts += [ps.q[self._rider_q], ps.qd[self._rider_v] * 0.2]
        return jp.concatenate(parts)
