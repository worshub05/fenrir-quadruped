"""Brax PPO training for the MJX quadruped env. Sized for a 6GB GPU."""
import argparse, functools, json, os, time
import jax
import jax.numpy as jnp

# Brax 0.14.x still calls jax.device_put_replicated, which JAX 0.12 removed.
if not hasattr(jax, "device_put_replicated"):
    def _device_put_replicated(x, devices):
        n = len(devices)
        def _rep(y):
            y = jnp.asarray(y)
            return jax.device_put(jnp.broadcast_to(y, (n,) + y.shape))
        return jax.tree_util.tree_map(_rep, x)
    jax.device_put_replicated = _device_put_replicated

from brax.io import model
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as ppo
from fenrir_env import QuadrupedEnv, XML_PATH

p = argparse.ArgumentParser()
p.add_argument("--xml", default=XML_PATH)
p.add_argument("--num-envs", type=int, default=2048)
p.add_argument("--timesteps", type=int, default=100_000_000)
p.add_argument("--episode-length", type=int, default=1000)
p.add_argument("--batch-size", type=int, default=256)
p.add_argument("--unroll-length", type=int, default=20)
p.add_argument("--num-minibatches", type=int, default=32)
p.add_argument("--num-evals", type=int, default=10)
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--logdir", default="runs/go2_flat")
a = p.parse_args()

os.makedirs(a.logdir, exist_ok=True)
env = QuadrupedEnv(xml_path=a.xml)
print(f"device: {jax.devices()}  num_envs={a.num_envs}")

t0 = time.time()
hist = []

def progress(step, metrics):
    el = time.time() - t0
    rew = float(metrics.get("eval/episode_reward", 0.0))
    ln = float(metrics.get("eval/avg_episode_length", 0.0))
    print(f"{el/60:7.1f} min | step {step:>12,} | reward {rew:8.2f} "
          f"| ep_len {ln:7.1f} | {step/el if el>0 else 0:,.0f} steps/s", flush=True)
    hist.append({"t_min": el/60, "step": int(step), "reward": rew, "ep_len": ln})
    with open(os.path.join(a.logdir, "progress.json"), "w") as f:
        json.dump(hist, f, indent=1)

network_factory = functools.partial(
    ppo_networks.make_ppo_networks,
    policy_hidden_layer_sizes=(128, 128, 128),
    value_hidden_layer_sizes=(256, 256, 256),
)

make_inference_fn, params, _ = ppo.train(
    environment=env, num_timesteps=a.timesteps, num_evals=a.num_evals,
    episode_length=a.episode_length, num_envs=a.num_envs,
    batch_size=a.batch_size, unroll_length=a.unroll_length,
    num_minibatches=a.num_minibatches, num_updates_per_batch=4,
    learning_rate=a.lr, entropy_cost=1e-2, discounting=0.97,
    gae_lambda=0.95, reward_scaling=1.0, normalize_observations=True,
    action_repeat=1, network_factory=network_factory,
    seed=a.seed, progress_fn=progress)

out = os.path.join(a.logdir, "policy_params")
model.save_params(out, params)
print(f"\ndone in {(time.time()-t0)/60:.1f} min -> {out}")
