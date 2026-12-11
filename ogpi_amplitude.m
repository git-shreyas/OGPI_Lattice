function A = ogpi_amplitude(m,cfg,rho,off)
%OGPI_AMPLITUDE  Amplitude (m/s^2 rms) such that the peak force in the most loaded slip-prone bar of the ELASTIC
%   model equals rho*F_y.  rho is the activation ratio.
if nargin < 4, off = 0; end
th = cfg.theta_nom; Fy_nom = exp(th(4)); thl = th; thl(4) = log(1e7);
[~,~,~,~,~,info] = ogpi_simulate(m,cfg,thl,0.0025,cfg.T,1.0,(1:m.ndof)','off',off);
Nmax = max(info.Npk(m.isj));
A = rho*Fy_nom/Nmax;
end
