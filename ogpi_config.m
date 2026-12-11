function cfg = ogpi_config()
%OGPI_CONFIG  Numerical and study settings shared by all functions.
%   cfg.theta_nom = [ln s_c, ln s_b, ln kappa, ln F_y, ln xi]  (log-parameters)
cfg.eps_s    = 1e-3;     % smoothing width of sign() in the Bouc-Wen law
cfg.alpha    = 0.05;     % post-slip stiffness ratio (fixed, known)
cfg.nbw      = 2.0;      % Bouc-Wen exponent (fixed, known)
cfg.sub_frac = 0.3;      % max joint increment per local sub-step (units of yield displacement)
cfg.T        = 4.0;      % record length [s]
cfg.dt_fit   = 0.000625; % time step of the identification model [s]
cfg.dt_true  = 0.0003125;% time step used to generate "measured" data (avoids the inverse crime)
cfg.fs       = 200.0;    % sensor sampling rate [Hz]
cfg.fc       = 25.0;     % measurement low-pass cut-off [Hz]
cfg.noise    = 0.03;     % noise std = noise * global rms of the clean response
cfg.theta_nom = [0, 0, log(4.0), log(15e3), log(0.02)];
cfg.lo = [-2.0, -2.0, log(0.3), log(300.0), log(1e-3)];
cfg.hi = [ 2.0,  2.0, log(60.0), log(3e6),  log(0.3)];
cfg.pnames = {'ln s_c','ln s_b','ln kappa','ln F_y','ln xi'};
end
