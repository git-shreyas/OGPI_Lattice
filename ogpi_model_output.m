function Y = ogpi_model_output(m,cfg,theta,A,outidx,varargin)
%OGPI_MODEL_OUTPUT  Filtered 200 Hz acceleration at the requested DOFs for the identification model (dt_fit).
%   Options: 'off','boundary','nbw','dt','T','ag_fun' (function handle t -> ground acceleration).
opt = struct('off',0,'boundary',[],'nbw',cfg.nbw,'dt',cfg.dt_fit,'T',cfg.T,'ag_fun',[]);
for i = 1:2:numel(varargin), opt.(varargin{i}) = varargin{i+1}; end
ag = [];
if ~isempty(opt.ag_fun), ag = opt.ag_fun((0:round(opt.T/opt.dt))'*opt.dt); end
Ys = ogpi_simulate(m,cfg,theta,opt.dt,opt.T,A,outidx,'off',opt.off,'boundary',opt.boundary,'nbw',opt.nbw,'ag',ag);
Y = ogpi_measure(Ys,round(1.0/cfg.fs/opt.dt),cfg);
end
