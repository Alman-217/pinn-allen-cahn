"""
Core PINN components (JAX): MLP, Allen-Cahn residual, and the three loss-term
weighting strategies compared in this project:

  1. baseline        - fixed equal weights (vanilla PINN)
  2. gradnorm         - heuristic gradient-norm balancing (Wang et al. 2021 style)
  3. self_adaptive    - learnable per-point weights via min-max optimization
                        (McClenny & Braga-Neto 2020 style "SA-PINN")
  4. sa_rad           - self_adaptive + residual-based adaptive resampling (RAD)
"""
import jax
import jax.numpy as jnp
from jax import random
import numpy as np

EPS = 0.1  # "easy" benchmark used in the first experiment

# "Hard" benchmark matching McClenny & Braga-Neto (2020), SA-PINN paper:
#   u_t - 0.0001 u_xx + 5u^3 - 5u = 0  <=>  u_t = 0.0001 u_xx - 5u^3 + 5u
HARD_D = 0.0001   # diffusion coefficient (their "eps^2" equivalent)
HARD_A = 5.0      # reaction coefficient


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------
def init_mlp(layer_sizes, key):
    params = []
    keys = random.split(key, len(layer_sizes) - 1)
    for i, k in enumerate(keys):
        fan_in, fan_out = layer_sizes[i], layer_sizes[i + 1]
        std = jnp.sqrt(2.0 / (fan_in + fan_out))  # Xavier
        w = random.normal(k, (fan_in, fan_out)) * std
        b = jnp.zeros(fan_out)
        params.append((w, b))
    return params


def mlp_forward(params, xt):
    h = xt
    for (w, b) in params[:-1]:
        h = jnp.tanh(h @ w + b)
    w, b = params[-1]
    return (h @ w + b)[..., 0]


def u_fn(params, x, t):
    xt = jnp.stack([x, t], axis=-1)
    return mlp_forward(params, xt)


# ---------------------------------------------------------------------------
# PDE residual via automatic differentiation
# ---------------------------------------------------------------------------
def residual_fn(params, x, t, eps=EPS, mode="easy"):
    def u_scalar(x_, t_):
        return u_fn(params, x_[None], t_[None])[0]

    u_t = jax.vmap(jax.grad(u_scalar, argnums=1))(x, t)
    u_x = jax.vmap(jax.grad(u_scalar, argnums=0))(x, t)

    def u_x_scalar(x_, t_):
        return jax.grad(u_scalar, argnums=0)(x_, t_)

    u_xx = jax.vmap(jax.grad(u_x_scalar, argnums=0))(x, t)
    u = u_fn(params, x, t)
    if mode == "easy":
        return u_t - eps**2 * u_xx - u + u**3
    else:  # "hard": matches published SA-PINN Allen-Cahn benchmark exactly
        return u_t - HARD_D * u_xx + HARD_A * u**3 - HARD_A * u


def bc_residual(params, t, eps=EPS):
    # periodic BC: u(-1,t)=u(1,t) and u_x(-1,t)=u_x(1,t)
    xl = -jnp.ones_like(t)
    xr = jnp.ones_like(t)
    u_l = u_fn(params, xl, t)
    u_r = u_fn(params, xr, t)

    def u_scalar(x_, t_):
        return u_fn(params, x_[None], t_[None])[0]

    ux_l = jax.vmap(jax.grad(u_scalar, argnums=0))(xl, t)
    ux_r = jax.vmap(jax.grad(u_scalar, argnums=0))(xr, t)
    return (u_l - u_r), (ux_l - ux_r)


def ic_residual(params, x):
    t0 = jnp.zeros_like(x)
    u0_true = x**2 * jnp.cos(jnp.pi * x)
    u0_pred = u_fn(params, x, t0)
    return u0_pred - u0_true


# ---------------------------------------------------------------------------
# Data generation (collocation points)
# ---------------------------------------------------------------------------
def sample_points(key, n_f, n_ic, n_bc):
    k1, k2, k3 = random.split(key, 3)
    x_f = random.uniform(k1, (n_f,), minval=-1.0, maxval=1.0)
    t_f = random.uniform(k1, (n_f,), minval=0.0, maxval=1.0)
    x_ic = random.uniform(k2, (n_ic,), minval=-1.0, maxval=1.0)
    t_bc = random.uniform(k3, (n_bc,), minval=0.0, maxval=1.0)
    return x_f, t_f, x_ic, t_bc
