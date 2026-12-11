function [Y,E,freqs,t,ag,info] = ogpi_simulate(m,cfg,theta,dt,T,A,outidx,varargin)
%OGPI_SIMULATE  Forward simulation of the truss for a given log-parameter vector.
%   Name-value options: 'energy' (logical), 'ag' (ground acceleration), 'boundary' ([dof stiffness; ...]),
%   's0' (initial state), 'tstart', 'nbw', 'off' (excitation phase offset).
opt = struct('energy',false,'ag',[],'boundary',[],'s0',[],'tstart',0,'nbw',cfg.nbw,'off',0);
for i = 1:2:numel(varargin), opt.(varargin{i}) = varargin{i+1}; end
[kb,kj,Fy,xi] = ogpi_params(m,theta);
nd = m.ndof;
bd = zeros(0,1); bk = zeros(0,1);
if ~isempty(opt.boundary), bd = opt.boundary(:,1); bk = opt.boundary(:,2); end
st0.dj = zeros(m.nb,1); st0.z = zeros(m.nb,1); st0.dl = zeros(m.nb,1);
[~,Kd,~,~] = ogpi_assemble(zeros(nd,1),m,kb,kj,Fy,cfg,st0,false,opt.nbw);   % tangent at rest
[C,freqs] = ogpi_rayleigh(Kd,m.M,xi);                                      % damping from the structure alone
ns = round(T/dt); t = opt.tstart + (0:ns)'*dt;
if isempty(opt.ag), ag = ogpi_excitation(t,A,opt.off); else, ag = opt.ag; end
if isempty(opt.s0), s0 = zeros(2*nd+3*m.nb,1); else, s0 = opt.s0; end
[Y,E,Npk,sN,nfail] = ogpi_newmark(m,cfg,kb,kj,Fy,opt.nbw,C,bd,bk,ag,dt,outidx(:),opt.energy,s0);
info.Npk = Npk; info.sN = sN; info.nfail = nfail; info.freqs = freqs;
end
