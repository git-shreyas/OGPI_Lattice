"""Experiment layer for the transmission tower: re-targets og_exp_nn (same functions) to the tower model.
Patching happens at import, so spawned worker processes see the tower as well."""
import numpy as np
import og_exp_nn as _b
from og_tower import build_tower, xdof, ydof
_b._M = build_tower()
_b.CFG.update(T=8.0, dt_fit=0.001, dt_true=0.0005, fs=200.0, noise=0.03)
_b._AMP_CACHE.clear()
M = _b._M; CFG = _b.CFG
amplitude = _b.amplitude; model_output = _b.model_output; truth_data = _b.truth_data; noise_sigma = _b.noise_sigma
channel_info = _b.channel_info; crlb = _b.crlb; jac_fd = _b.jac_fd; PNAMES = _b.PNAMES; lm_fit = _b.lm_fit
# baseline layout: horizontal accelerometers on the right leg at 8, 12, 16.5, 24 and 30 m
LAY_T5 = [xdof(M, 2*l+1) for l in (2, 3, 4, 6, 8)]
ALL = list(range(M['ndof']))
