# FENRIR — Rider-Load-Aware Legged Locomotion

A rideable four-legged mobility platform, with the engineering effort on the
control stack rather than the chassis. Two things here are under-explored in
the literature and form the research contribution:

1. **Rider load as a first-class disturbance.** Existing high-payload quadruped
   work (ETH's Barry, Kirin) treats payload as unmodelled but largely static. A
   human rider is an active, shifting, partly compliant mass that moves in
   response to the robot's own motion.
2. **Affective behaviour for rider trust.** A rider cannot see the terrain the
   way the machine can, so the machine's own movement is the only channel it has
   to signal what it is about to do.

The onboard AI is called **Friday**: vision and foothold planning, voice and
posture intent, an expressive behaviour layer, and a safety supervisor.

## Status

| Phase | State |
|---|---|
| Toolchain and training stack | done |
| Reference quadruped locomotion env | done |
| Flat-ground baseline policy | training |
| Terrain curriculum | not started |
| Rider payload model | not started |
| FENRIR CAD, URDF and MJCF | not started |

## Stack

- **MuJoCo MJX + JAX** for policy training (GPU)
- **Brax PPO** for the RL algorithm
- **ROS 2 + Gazebo** for sensor simulation and integration (separate environment)

Trained on an NVIDIA RTX 3050 6GB laptop GPU under WSL2, which constrains
parallel environments to roughly 2048 and puts a 100M-step run at 7-10 hours.

## Setup

```bash
python3 -m venv .venv-mjx && source .venv-mjx/bin/activate
pip install mujoco mujoco-mjx "jax[cuda12]" brax
git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie.git
python -c "import jax; print(jax.devices())"   # expect CudaDevice
```

Note: `train_ppo.py` carries a shim for `jax.device_put_replicated`, which
Brax 0.14.x still calls and JAX 0.12 removed.

## Running

```bash
# throughput benchmark - finds the parallel-environment ceiling
python bench_mjx.py

# training
python train_ppo.py --num-envs 2048 --timesteps 100000000 --logdir runs/go2_flat
```

The reference robot is Unitree Go2 from MuJoCo Menagerie. Note that only some
Menagerie robots ship MJX-compatible XMLs — Go2, ANYmal C and Barkour do; Go1
and Spot do not. FENRIR's own MJCF replaces it once the CAD exists.

## Known limitations

- Reward set has no foot-contact or air-time terms, so gait quality is poor
- Flat ground only
- No rider payload model yet
- Brax's env pipeline is deprecated upstream; the reward and observation design
  carries over to whatever wrapper replaces it
