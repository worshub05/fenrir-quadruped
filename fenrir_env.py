"""MJX quadruped locomotion environment (Brax PPO compatible).
v1: flat ground, velocity-command tracking. Reference robot is Unitree Go2;
swap XML_PATH for FENRIR once its MJCF exists."""
import jax
import jax.numpy as jp
import mujoco
from brax import math
from brax.envs.base import PipelineEnv, State
from brax.io import mjcf

XML_PATH = "mujoco_menagerie/unitree_go2/scene_mjx.xml"


class QuadrupedEnv(PipelineEnv):
    def __init__(self, xml_path=XML_PATH, ctrl_dt=0.02, action_scale=0.3, **kwargs):
        mj_model = mujoco.MjModel.from_xml_path(xml_path)
        mj_model.opt.iterations = 4
        mj_model.opt.ls_iterations = 8
        sys = mjcf.load_model(mj_model)
        n_frames = int(round(ctrl_dt / sys.opt.timestep))
        super().__init__(sys=sys, backend="mjx", n_frames=n_frames, **kwargs)

        self._action_scale = action_scale
        self._init_q = jp.array(mj_model.keyframe("home").qpos)
        self._default_pose = jp.array(mj_model.keyframe("home").qpos[7:])
        self._lowers = jp.array(mj_model.actuator_ctrlrange[:, 0])
        self._uppers = jp.array(mj_model.actuator_ctrlrange[:, 1])
        self._nu = mj_model.nu

        self._w = dict(
            track_lin=1.5, track_ang=0.8, lin_z=-2.0, ang_xy=-0.05,
            orient=-5.0, torque=-2e-4, act_rate=-0.01,
            joint_limit=-1.0, alive=0.5, termination=-1.0,
        )
        self._sigma = 0.25
        self._min_height = 0.18

    def sample_command(self, rng):
        k1, k2, k3 = jax.random.split(rng, 3)
        return jp.array([
            jax.random.uniform(k1, minval=-0.6, maxval=1.0),
            jax.random.uniform(k2, minval=-0.5, maxval=0.5),
            jax.random.uniform(k3, minval=-0.7, maxval=0.7),
        ])

    def reset(self, rng):
        rng, k_cmd, k_q, k_v = jax.random.split(rng, 4)
        qpos = self._init_q.at[7:].add(
            jax.random.uniform(k_q, (self._nu,), minval=-0.05, maxval=0.05))
        qvel = jax.random.uniform(k_v, (self.sys.nv,), minval=-0.05, maxval=0.05)
        ps = self.pipeline_init(qpos, qvel)
        info = {"rng": rng, "command": self.sample_command(k_cmd),
                "last_act": jp.zeros(self._nu), "step": 0}
        metrics = {k: jp.zeros(()) for k in self._w}
        return State(ps, self._obs(ps, info), jp.zeros(()), jp.zeros(()), metrics, info)

    def step(self, state, action):
        target = jp.clip(self._default_pose + action * self._action_scale,
                         self._lowers, self._uppers)
        ps = self.pipeline_step(state.pipeline_state, target)

        inv = math.quat_inv(ps.x.rot[0])
        lin_b = math.rotate(ps.xd.vel[0], inv)
        ang_b = math.rotate(ps.xd.ang[0], inv)
        up = math.rotate(jp.array([0.0, 0.0, 1.0]), inv)
        cmd = state.info["command"]

        r = {}
        r["track_lin"] = self._w["track_lin"] * jp.exp(
            -jp.sum(jp.square(cmd[:2] - lin_b[:2])) / self._sigma)
        r["track_ang"] = self._w["track_ang"] * jp.exp(
            -jp.square(cmd[2] - ang_b[2]) / self._sigma)
        r["lin_z"] = self._w["lin_z"] * jp.square(lin_b[2])
        r["ang_xy"] = self._w["ang_xy"] * jp.sum(jp.square(ang_b[:2]))
        r["orient"] = self._w["orient"] * jp.sum(jp.square(up[:2]))
        r["torque"] = self._w["torque"] * jp.sum(jp.square(ps.qfrc_actuator[6:]))
        r["act_rate"] = self._w["act_rate"] * jp.sum(
            jp.square(action - state.info["last_act"]))
        q = ps.q[7:]
        r["joint_limit"] = self._w["joint_limit"] * jp.sum(
            jp.clip(self._lowers - q, 0, None) + jp.clip(q - self._uppers, 0, None))
        r["alive"] = self._w["alive"] * jp.ones(())

        done = jp.where((ps.x.pos[0, 2] < self._min_height) | (up[2] < 0.3), 1.0, 0.0)
        r["termination"] = self._w["termination"] * done
        reward = jp.clip(sum(r.values()), -10.0, 10.0)

        info = dict(state.info)
        info["last_act"] = action
        info["step"] = state.info["step"] + 1
        metrics = dict(state.metrics)
        metrics.update(r)
        return state.replace(pipeline_state=ps, obs=self._obs(ps, info),
                             reward=reward, done=done, metrics=metrics, info=info)

    def _obs(self, ps, info):
        inv = math.quat_inv(ps.x.rot[0])
        return jp.concatenate([
            math.rotate(ps.xd.vel[0], inv) * 2.0,
            math.rotate(ps.xd.ang[0], inv) * 0.25,
            math.rotate(jp.array([0.0, 0.0, -1.0]), inv),
            info["command"],
            ps.q[7:] - self._default_pose,
            ps.qd[6:] * 0.05,
            info["last_act"],
        ])
