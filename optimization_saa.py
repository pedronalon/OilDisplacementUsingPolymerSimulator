import numpy as np
import jax.numpy as jnp
import jax
import json
import time
from scipy.optimize import minimize
from scipy.stats import qmc, norm
from src.solvers.impes_jax import calc_prod_jax, dt_global_calculation
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
from collections import namedtuple
import logging
import sys
import os

jax.config.update('jax_platform_name', 'cpu')
jax.config.update("jax_enable_x64", True)
logging.getLogger("jax._src.xla_bridge").setLevel(logging.ERROR)

path = 'inputs/impes_input.json'
with open(path, 'r') as p:
    parameters_dict = json.load(p)

params_immutable = namedtuple('params_immutable', parameters_dict.keys())
parameters = params_immutable(**parameters_dict)

def generate_theta_samples(N=50, seed=42):
    # [krw0, kro0, nw, no]
    means  = np.array([
        parameters.krw0, parameters.kro0,
        parameters.nw, parameters.no,
    ])
    
    stds  = np.array([0.015, 0.030, 0.100, 0.150])  # 5% em krw0/nw/no e ~3.3% em kro0
    
    
    # lowers = 0.90 * means   # -10%
    # uppers = 1.10 * means   # +10%

    # stds   = 1e-8 * means
    # lowers = (1.0 - 1e-8) * means
    # uppers = (1.0 + 1e-8) * means



    # gera 50 amostras para cada um dos 5 parametros em termos de probabilidade [0,1]
    sampler = qmc.LatinHypercube(d=4, seed=seed)
    u = sampler.random(n=N) 

    # projeta as probabilidades diretamente na distribuição normal inteira N(mu, sigma^2)
    thetas = norm.ppf(u, loc=means, scale=stds)

    return jnp.array(thetas)  # shape (N, 4)

# N_samples = 50

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 27
N_samples = int(sys.argv[2]) if len(sys.argv) > 2 else 50


thetas = generate_theta_samples(N=N_samples, seed=seed)
dt_global, n_steps = dt_global_calculation(np.array(thetas), parameters)
print("\n")
print("dt_global = " , dt_global)

#nova função que vai receber os 50 cenarios gerados dos parametros amotrados de uma unica vez
calc_prod_batch = jax.jit(
jax.vmap(calc_prod_jax, in_axes=(None, 0, None, None, None)),
    static_argnames=['parameters', 'n_steps']
)

W_1 = 1.0
W_2 = 55.0

def expected_profit(t_inj):
    t_inj = jnp.squeeze(t_inj)
    prods = calc_prod_batch(t_inj, thetas, parameters, dt_global, n_steps)
    profits = W_1 * prods - W_2 * t_inj
    return -jnp.mean(profits)

@jax.jit
def value_and_grad_fwd(t_inj):
    return jax.jvp(expected_profit, (t_inj,), (1.0,))

# callback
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
            f"E[F] = {-last_eval['val']:.2f} | G = {last_eval['grad']:.4f}"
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
print(expected_profit(186.3))
print('\n')
sol = optmz_jax()
end = time.perf_counter()

print("\n" + "=" * 60)
print("SUMMARY - OTIMIZAÇÃO SAA")
print("=" * 60)
print(f"Seed              : {seed}")
print(f"Amostras (N)      : {N_samples}")
print(f"dt_global         : {dt_global:.6f} | n_steps: {n_steps}")
print(f"t_inj ótimo (SAA) : {sol.x[0]:.4f}")
print(f"E[F] ótimo (RP)   : {-sol.fun:.2f}")
print(f"Tempo de execução : {end - start:.2f} s")
print(f"Device            : {jax.devices()}")
print("-" * 60)
print("SAÍDA SCIPY (minimize):")
print(sol)
print("=" * 60 + "\n")

print(" elapsed time:", end - start)
print(jax.devices())

#
# brute-force landscape x optimized solution
#


t_grid = jnp.linspace(0.0, parameters.tf, 20)
curvas_individuais = np.zeros((len(t_grid), N_samples))

for i, t_val in enumerate(t_grid):
    prods = calc_prod_batch(t_val, thetas, parameters, dt_global, n_steps)
    curvas_individuais[i, :] = W_1 * np.array(prods) - W_2 * float(t_val)

lucro_medio = np.mean(curvas_individuais, axis=1)

plt.figure(figsize=(12, 8))
plt.plot(t_grid, curvas_individuais, color='gray', alpha=0.2)
plt.plot(t_grid, lucro_medio, color='blue', linewidth=2.5, label='Lucro Esperado E[F]')
plt.scatter(sol.x[0], -sol.fun, label=f'Ótimo SAA (t* = {sol.x[0]:.1f})', marker='^', color='red', s=120, zorder=5)

plt.xlabel("Tempo de injeção (t_inj)")
plt.ylabel("Lucro")
plt.title(f"Otimização Sob Incerteza (SAA com {N_samples} amostras LHS - 4 parâmetros)")
plt.grid(True)
os.makedirs("outputs/plots", exist_ok=True)
plt.savefig(f"outputs/plots/curvas_saa_N{N_samples}_seed{seed}.png", dpi=300)
plt.close()



#
# Gráfico de incerteza da permeabilidade relativa (K_rel x Sw)
#
thetas_np = np.array(thetas)  # shape (N, 4): [krw0, kro0, nw, no]
Swc = parameters.Swc
Sor = parameters.Sor

Sw = np.linspace(Swc, 1.0 - Sor, 300)
sn = np.clip((Sw - Swc) / (1.0 - Swc - Sor), 0.0, 1.0)

krw_samples = thetas_np[:, 0:1] * (sn[None, :] ** thetas_np[:, 2:3])
kro_samples = thetas_np[:, 1:2] * ((1.0 - sn[None, :]) ** thetas_np[:, 3:4])

krw_nom = parameters.krw0 * (sn ** parameters.nw)
kro_nom = parameters.kro0 * ((1.0 - sn) ** parameters.no)

krw_min, krw_max = krw_samples.min(axis=0), krw_samples.max(axis=0)
kro_min, kro_max = kro_samples.min(axis=0), kro_samples.max(axis=0)

plt.figure(figsize=(10, 6))
plt.fill_between(Sw, krw_min, krw_max, color='tab:blue', alpha=0.25, label=r'Incerteza $k_{rw}$ (min–max)')
plt.plot(Sw, krw_nom, color='tab:blue', linewidth=2.2, label=r'$k_{rw}$ nominal')

plt.fill_between(Sw, kro_min, kro_max, color='tab:red', alpha=0.25, label=r'Incerteza $k_{ro}$ (min–max)')
plt.plot(Sw, kro_nom, color='tab:red', linewidth=2.2, label=r'$k_{ro}$ nominal')

plt.axvline(Swc, color='gray', linestyle='--', linewidth=1.0, alpha=0.7)
plt.axvline(1.0 - Sor, color='gray', linestyle='--', linewidth=1.0, alpha=0.7)

plt.xlim(0.0, 1.0)
plt.ylim(0.0, 1.05)
plt.xlabel(r"Saturação de água ($S_w$)")
plt.ylabel(r"Permeabilidade relativa ($k_{rel}$)")
plt.title(f"Envelope de Incerteza das Curvas de Permeabilidade Relativa (N={N_samples}, seed={seed})")
plt.grid(True, alpha=0.4)
plt.legend(loc='upper right')

os.makedirs("outputs/plots", exist_ok=True)
plt.savefig(f"outputs/plots/krel_N{N_samples}_seed{seed}.png", dpi=300, bbox_inches='tight')
plt.close()







# def profit(t_inj):
    
#     # t_inj = t_inj_arr[0] 
#     t_inj = jnp.squeeze(t_inj)

#     prod = calc_prod_jax(t_inj,parameters)

#     # custo goma xantana 48,90R$/kg , considerando 500ppm de polimero (0.0005kg), 
#     # com uma vazao de entrada de 685ft³/dia, 685ft³ é aproximadamente 19000kg, então 
#     # usamos 9,5kg de polimero por dia, totalizando 464,55R$/dia 
#     # barril petroleo 5,6146ft³, valendo aproximadamente 388,29 R$

#     # f = (prod/volume)*price - (lmbd*t_inj)
#     # f  = prod - 2*t_inj

#     # price, volume, lmbd = 388.29, 5.6146, 464.55
#     # f = (prod / volume) * price - lmbd * t_inj     # R$
#     # return -f / 1e6                                 # milhões de R$
    
#     # return -f

#     #nova função peso

#     w_1 = 1.0
#     w_2 = 55.0

#     f = w_1*prod - w_2*t_inj

#     return -f

# jacobian_rev = jax.jit(jax.jacfwd(profit))
# profit_jit = jax.jit(profit)

# # @jax.jit
# # def fwd(t_inj):
# #     value, grad = jax.jvp(profit,(t_inj,),(1.0,))
# #     return value, grad

# # f_jax_jit = jax.jit(jax.value_and_grad(profit,argnums=0))
# # fun = jax.value_and_grad(profit,argnums=0)

# def F(t_inj_arr):
#     t_inj = t_inj_arr[0]
#     # value, grad = f_jax_jit(t_inj)
#     # value, grad = fwd(t_inj)
#     value = profit_jit(t_inj)
#     grad = jacobian_rev(t_inj)
#     return float(value), np.array([float (grad)])

# cont = 0 





# def optmz_jax(): 

#     def callback(xk):
#         global cont
#         val , grad= F(xk)
#         print(" It : {} , t_inj = {} , F = {} , G = {} ".format(cont,xk[0],-val,grad[0]))
#         cont+=1

#     sol = minimize(F,x0 = 10.00,  
#                    method='L-BFGS-B', 
#                    bounds=[(0.0,parameters.tf)], 
#                    jac=True,
#                    options={'ftol':1e-9,'gtol':1e-9}, 
#                    callback = callback)
#     print(sol)
#     return sol