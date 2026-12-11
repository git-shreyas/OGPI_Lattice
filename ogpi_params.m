function [kb,kj,Fy,xi] = ogpi_params(m,theta)
%OGPI_PARAMS  Map log-parameters theta = [ln s_c, ln s_b, ln kappa, ln F_y, ln xi] to model parameters.
sc = exp(theta(1)); sb = exp(theta(2)); kap = exp(theta(3)); Fy = exp(theta(4)); xi = exp(theta(5));
sc_sb = sb*ones(m.nb,1); sc_sb(m.kind==0) = sc;
kb = m.kb0.*sc_sb;
kj = kap*kb;
end
