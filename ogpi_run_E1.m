function out = ogpi_run_E1(rhos,nbws)
%OGPI_RUN_E1  Regime-dependent identifiability: Fisher information of all parameters versus the activation ratio rho
%   and the Bouc-Wen exponent n.  Saves results/E1.mat.  Default: 10 rho values x n in {2,4}  (20 Jacobians).
cfg = ogpi_config(); m = ogpi_build_model();
if nargin < 1 || isempty(rhos), rhos = [0.1 0.2 0.35 0.5 0.75 1.0 1.5 2.0 4.0 8.0]; end
if nargin < 2 || isempty(nbws), nbws = [2 4]; end
lay = [1 5 9 11 7];                       % layout S5 (1-based DOFs): x at nodes 3,5,7 left column, 8 right top, 6
Fall = zeros(numel(nbws),numel(rhos),m.ndof,5,5);
jobs = [];
for a = 1:numel(nbws), for b = 1:numel(rhos), jobs(end+1,:) = [a b]; end, end %#ok<AGROW>
Fc = cell(size(jobs,1),1);
use_par = ogpi_has_parallel();
if use_par
    parfor j = 1:size(jobs,1)
        A = ogpi_amplitude(m,cfg,rhos(jobs(j,2)));
        Fc{j} = ogpi_channel_info(m,cfg,cfg.theta_nom,A,'nbw',nbws(jobs(j,1)));
    end
else
    for j = 1:size(jobs,1)
        A = ogpi_amplitude(m,cfg,rhos(jobs(j,2)));
        Fc{j} = ogpi_channel_info(m,cfg,cfg.theta_nom,A,'nbw',nbws(jobs(j,1)));
        fprintf('E1: n=%g rho=%.2f done\n',nbws(jobs(j,1)),rhos(jobs(j,2)));
    end
end
for j = 1:size(jobs,1), Fall(jobs(j,1),jobs(j,2),:,:,:) = Fc{j}; end
sd = zeros(numel(nbws),numel(rhos),5); cnd = zeros(numel(nbws),numel(rhos)); sdc = zeros(numel(nbws),numel(rhos));
for a = 1:numel(nbws)
    for b = 1:numel(rhos)
        Fs = squeeze(sum(Fall(a,b,lay,:,:),3));
        [s,ev] = ogpi_crlb(Fs); sd(a,b,:) = s; cnd(a,b) = ev(end)/ev(1);
        sdc(a,b) = 1/sqrt(Fs(4,4));      % std(ln F_y) with all other parameters known
    end
end
out.rhos = rhos; out.nbws = nbws; out.F = Fall; out.sd = sd; out.cond = cnd; out.sd_cond_Fy = sdc;
% log-log slopes of the conditional F_y standard deviation (prediction: -n)
for a = 1:numel(nbws)
    for rg = [1 4; 2 4; 3 5]'
        if rg(2) > numel(rhos), rg(2) = numel(rhos); end
        if rg(2) - rg(1) < 1, continue; end
        c = polyfit(log(rhos(rg(1):rg(2))),log(sdc(a,rg(1):rg(2))),1);
        fprintf('n=%g: slope of std(ln F_y | others known) for rho in [%.2f,%.2f] = %.2f (prediction %.0f)\n',nbws(a),rhos(rg(1)),rhos(rg(2)),c(1),-nbws(a));
    end
end
if ~exist('results','dir'), mkdir('results'); end
save('-v7','results/E1.mat','out');
end
