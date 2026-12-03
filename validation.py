import os
import sys
import json
import time
import logging
from collections import namedtuple

import numpy as np
import jax
import jax.numpy as jnp
from scipy.stats import qmc, norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.solvers.impes_jax import calc_prod_jax, dt_global_calculation

jax.config.update('jax_platform_name', 'cpu')
jax.config.update("jax_enable_x64", True)
logging.getLogger("jax._src.xla_bridge").setLevel(logging.ERROR)

with open('inputs/impes_input.json', 'r') as p:
    parameters_dict = json.load(p)

params_immutable = namedtuple('params_immutable', parameters_dict.keys())
parameters = params_immutable(**parameters_dict)

W_1 = 1.0
W_2 = 55.0

t_inj_det = 186.30   
t_inj_saa = 186.00

N_val = 20         
seed_val = 999


def generate_validation_samples(N=20, seed=999):

    means = np.array([
        parameters.krw0, parameters.kro0,
        parameters.nw, parameters.no,
    ])
    stds = np.array([0.015, 0.030, 0.100, 0.150])

    sampler = qmc.LatinHypercube(d=4, seed=seed)
    u = sampler.random(n=N)
    thetas = norm.ppf(u, loc=means, scale=stds)


    return jnp.array(thetas)


calc_prod_batch = jax.jit(
    jax.vmap(calc_prod_jax, in_axes=(None, 0, None, None, None)),
    static_argnames=['parameters', 'n_steps']
)

def profit_calculation(t_inj, thetas, dt_global, n_steps):
    prods = calc_prod_batch(float(t_inj), thetas, parameters, dt_global, n_steps)
    profits = W_1 * np.array(prods) - W_2 * float(t_inj)
    return profits


thetas_val = generate_validation_samples(N=N_val, seed=seed_val)
dt_val, n_steps_val = dt_global_calculation(np.array(thetas_val), parameters)

J_saa = profit_calculation(t_inj_saa, thetas_val, dt_val, n_steps_val)
J_det = profit_calculation(t_inj_det, thetas_val, dt_val, n_steps_val) 

mean_saa = np.mean(J_saa)
std_saa = np.std(J_saa) / np.sqrt(N_val)

mean_det = np.mean(J_det)
std_det = np.std(J_det) / np.sqrt(N_val)

vss = mean_saa - mean_det

print(f"\nMean J_saa : {mean_saa} ± {std_saa}")
print(f"Mean J_det : {mean_det} ± {std_det}")
print(f"VSS : {vss}\n")