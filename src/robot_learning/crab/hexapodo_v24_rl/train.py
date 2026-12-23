"""Entrena con PPO (Brax) en MJX.
   python train.py                          corrida completa (GPU)
   python train.py --pasos 20e6 --envs 2048 más corta o con menos memoria
   python train.py --desde salida/politica.pkl   continúa desde una política guardada
"""
import argparse, functools, json, os, pathlib, pickle, time
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", ".85")
import jax, numpy as np
if not hasattr(jax, "device_put_replicated"):         # JAX nuevo la quitó y Brax 0.14 aún la usa
    jax.device_put_replicated = lambda x, disp: jax.tree.map(lambda v: jax.numpy.stack([v] * len(disp)), x)
from brax.training.agents.ppo import train as ppo, networks
from brax.envs.wrappers import training as W
import config as C
from env import Hexapodo


def guardar(params, carpeta):
    """politica.pkl para seguir entrenando; politica.npz para usarla sin JAX (evaluar.py y robot real)."""
    with open(carpeta / "politica.pkl", "wb") as f: pickle.dump(jax.device_get(params), f)
    norma, pol = jax.device_get(params[0]), jax.device_get(params[1])
    capas = {}
    def junta(t):
        for k, v in t.items():
            if isinstance(v, dict) and "kernel" in v: capas[k] = v
            elif isinstance(v, dict): junta(v)
    junta(pol["params"])
    orden = sorted(capas, key=lambda k: (not k.startswith("hidden"), k)) if any(k.startswith("hidden") for k in capas) else sorted(capas)
    pesos = {f"w{i}": np.array(capas[k]["kernel"]) for i, k in enumerate(orden)} | {f"b{i}": np.array(capas[k]["bias"]) for i, k in enumerate(orden)}
    np.savez(carpeta / "politica.npz", media=np.array(norma.mean["state"]), desv=np.array(norma.std["state"]), capas=len(orden), **pesos)


def red():
    chico = lambda **k: jax.nn.initializers.variance_scaling(.01, "fan_in", "uniform")   # parte pegada a la marcha de referencia
    return functools.partial(networks.make_ppo_networks, policy_hidden_layer_sizes=C.RED_POLITICA, value_hidden_layer_sizes=C.RED_VALOR,
                             policy_obs_key="state", value_obs_key="privileged_state", distribution_type="normal", noise_std_type="log",
                             init_noise_std=.15, mean_kernel_init_fn=chico)


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--pasos", type=float); a.add_argument("--envs", type=int); a.add_argument("--lote", type=int)
    a.add_argument("--minilotes", type=int); a.add_argument("--evals", type=int); a.add_argument("--semilla", type=int, default=0)
    a.add_argument("--desde"); a.add_argument("--envs-eval", type=int, default=128); a.add_argument("--salida", default="salida"); a = a.parse_args()
    cfg = dict(C.PPO); [cfg.__setitem__(k, v) for k, v in dict(num_timesteps=a.pasos and int(a.pasos), num_envs=a.envs, batch_size=a.lote, num_minibatches=a.minilotes, num_evals=a.evals).items() if v]
    if cfg["batch_size"] * cfg["num_minibatches"] % cfg["num_envs"]: raise SystemExit("lote x minilotes debe ser múltiplo de envs")
    carpeta = pathlib.Path(a.salida); carpeta.mkdir(parents=True, exist_ok=True); print("dispositivos:", jax.devices()); t0 = time.time()

    def progreso(n, m):
        r = {k.removeprefix("eval/"): float(v) for k, v in m.items() if np.ndim(v) == 0}
        largo = max(r.get("avg_episode_length", 0), 1)
        print(f"{n/1e6:7.2f} M  {(time.time()-t0)/60:5.1f} min  premio {r.get('episode_reward', 0):7.2f}  dura {largo*C.DT:5.1f} s  error vel {r.get('episode_error_v', 0)/largo*1000:5.1f} mm/s", flush=True)
        with open(carpeta / "progreso.jsonl", "a") as f: f.write(json.dumps(dict(pasos=int(n), **r)) + "\n")

    ppo.train(environment=Hexapodo(), eval_env=Hexapodo(), wrap_env_fn=lambda e, episode_length=1000, action_repeat=1, randomization_fn=None: W.wrap(e, episode_length, action_repeat),
              network_factory=red(), progress_fn=progreso, policy_params_fn=lambda n, _, p: guardar(p, carpeta), num_eval_envs=a.envs_eval, deterministic_eval=True,
              restore_params=pickle.load(open(a.desde, "rb")) if a.desde else None, seed=a.semilla, **cfg)
    print("listo:", carpeta / "politica.npz")
