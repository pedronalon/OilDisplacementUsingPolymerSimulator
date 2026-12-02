import numpy as np
import jax.numpy as jnp
import jax
import json
import time
from scipy.optimize import minimize
from src.solvers.impes_jax import calc_prod_jax, dt_calculation
import matplotlib.pyplot as plt
from collections import namedtuple
import logging

jax.config.update('jax_platform_name', 'cpu')
jax.config.update("jax_enable_x64", True)
logging.getLogger("jax._src.xla_bridge").setLevel(logging.ERROR)

path = 'inputs/impes_input.json'
with open(path, 'r') as p:
    parameters_dict = json.load(p)

params_immutable = namedtuple('params_immutable', parameters_dict.keys())
parameters = params_immutable(**parameters_dict)

# Parâmetros nominais fixos (sem incerteza)
theta_nominal = jnp.array([
    parameters.krw0, parameters.kro0,
    parameters.nw, parameters.no
])

dt = float(dt_calculation(parameters))
n_steps = int(round(parameters.tf / dt))
print("\ndt =", dt)

W_1 = 1.0
W_2 = 55.0

def profit(t_inj):
    t_inj = jnp.squeeze(t_inj)
    prod = calc_prod_jax(t_inj, theta_nominal, parameters, dt, n_steps)
    f = W_1 * prod - W_2 * t_inj
    return -f

@jax.jit
def value_and_grad_fwd(t_inj):
    return jax.jvp(profit, (t_inj,), (1.0,))

last_eval = {"val": 0.0, "grad": 0.0}

def F(t_inj_arr):
    t_inj = t_inj_arr[0]
    value, grad = value_and_grad_fwd(t_inj)
    v, g = float(value), float(grad)
    last_eval["val"], last_eval["grad"] = v, g
    return v, np.array([g])

cont = 0

def optmz_jax():
    def callback(xk):
        global cont
        print(
            f" It : {cont:02d} | t_inj = {xk[0]:.4f} | "
            f"F = {-last_eval['val']:.2f} | G = {last_eval['grad']:.4f}"
        )
        cont += 1

    sol = minimize(
        F,
        x0=np.array([10.0]),
        method='L-BFGS-B',
        bounds=[(0.0, parameters.tf)],
        jac=True,
        options={'ftol': 1e-6, 'gtol': 1e-4},
        callback=callback
    )
    print(sol)
    return sol

# run optimization
start = time.perf_counter()
sol = optmz_jax()
end = time.perf_counter()
print(" elapsed time:", end - start)
print(jax.devices())

# curva de lucro determinística
t_grid = jnp.linspace(0.0, parameters.tf, 20)
lucros = np.array([-float(profit(t_val)) for t_val in t_grid])

plt.figure(figsize=(12, 8))
plt.plot(t_grid, lucros, color='blue', linewidth=2.5, label='Lucro F(t_inj)')
plt.scatter(sol.x[0], -sol.fun, label=f'Ótimo Determinístico (t* = {sol.x[0]:.1f})', marker='^', color='red', s=120, zorder=5)

plt.xlabel("Tempo de injeção (t_inj)")
plt.ylabel("Lucro")
plt.title("Otimização Determinística")
plt.grid(True)
plt.legend()
plt.savefig("outputs/curva_det.png", dpi=300)
plt.show()