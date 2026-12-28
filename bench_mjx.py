import time, os, jax, jax.numpy as jnp, mujoco
from mujoco import mjx

path = "mujoco_menagerie/unitree_go2/scene_mjx.xml"
assert os.path.exists(path), "run this from ~/fenrir"
m  = mujoco.MjModel.from_xml_path(path)
mx = mjx.put_model(m)
print(f"model: {path}   nq={m.nq}  nu={m.nu}")

step = jax.jit(jax.vmap(mjx.step, in_axes=(None, 0)))
for N in (256, 512, 1024, 2048, 4096, 8192):
    try:
        b = jax.vmap(lambda _: mjx.make_data(mx))(jnp.arange(N))
        b = step(mx, b); jax.block_until_ready(b)
        t0 = time.time()
        for _ in range(100):
            b = step(mx, b)
        jax.block_until_ready(b)
        dt = time.time() - t0
        print(f"N={N:5d}   {100*N/dt:,.0f} physics steps/s")
        del b
    except Exception as e:
        print(f"N={N:5d}   FAILED ({type(e).__name__}) - ceiling reached")
        break
