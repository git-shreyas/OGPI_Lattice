function res = ogpi_run_E2(nmc,rhos)
%OGPI_RUN_E2  Monte Carlo identification: hysteretic model (H) versus linear slip-ignoring model (L).
%   For each activation ratio rho and noise realisation: fit, then score on a held-out record and on a record with
%   twice the amplitude.  Saves results/E2.mat.  Default nmc = 30 (full study); use nmc = 3 for a quick look.
cfg = ogpi_config(); m = ogpi_build_model();
if nargin < 1, nmc = 30; end
if nargin < 2, rhos = [0.5 2.0 5.0]; end
S5 = [1 5 9 11 7]'; ALL = (1:m.ndof)'; UNM = setdiff(ALL,S5);
OFF = 0.37;
jobs = []; 
for c = 1:2, for r = 1:numel(rhos), for s = 1:nmc, jobs(end+1,:) = [c r s]; end, end, end %#ok<AGROW>
R = cell(size(jobs,1),1);
if ogpi_has_parallel()
    parfor j = 1:size(jobs,1), R{j} = e2_task(m,cfg,jobs(j,:),rhos,S5,ALL,UNM,OFF); end
else
    for j = 1:size(jobs,1)
        R{j} = e2_task(m,cfg,jobs(j,:),rhos,S5,ALL,UNM,OFF);
        fprintf('E2: job %d/%d\n',j,size(jobs,1));
    end
end
res = [R{:}];
if ~exist('results','dir'), mkdir('results'); end
save('-v7','results/E2.mat','res','rhos','nmc');
clsn = {'H','L'};
for r = 1:numel(rhos)
    fprintf('\n=== rho = %.1f (N = %d) ===\n',rhos(r),nmc);
    for c = 1:2
        sel = [res.cls]==c & [res.rho]==rhos(r);
        Th = vertcat(res(sel).theta); err = Th - ones(size(Th,1),1)*cfg.theta_nom;
        fprintf(' model %s: mean err %s\n          std      %s\n',clsn{c},mat2str(mean(err,1),4),mat2str(std(err,0,1),4));
        fprintf('          held-out rel.err median %.3e (unmeasured DOFs %.3e); 2x amplitude median %.3e (max %.3e)\n',...
            median([res(sel).heldout]),median([res(sel).heldout_unmeasured]),median([res(sel).x2amp]),max([res(sel).x2amp]));
    end
end
end

function out = e2_task(m,cfg,job,rhos,S5,ALL,UNM,OFF)
cls = job(1); rho = rhos(job(2)); seed = job(3);
rng(1000+seed);
A = ogpi_amplitude(m,cfg,rho);
Yc = ogpi_truth_data(m,cfg,cfg.theta_nom,A); sig = ogpi_noise_sigma(Yc,cfg.noise);
Yd = (Yc + sig(1)*randn(size(Yc)));  Yd = Yd(S5,:);
th0 = cfg.theta_nom + (2*(rand(1,5)>0.5)-1).*(0.15+0.2*rand(1,5));
if cls == 1
    free = 1:5; base = th0;
else
    free = [1 2 5]; base = th0; base(3) = log(1e4); base(4) = log(1e7);
end
resid = @(th) reshape((ogpi_model_output(m,cfg,th,A,S5) - Yd)/sig(1),[],1);
[th,cost,nsim,it] = ogpi_lm_fit(resid,base,free,cfg,40);
out.cls = cls; out.rho = rho; out.seed = seed; out.theta = th; out.cost = cost; out.nsim = nsim; out.it = it;
Ah = ogpi_amplitude(m,cfg,rho,OFF);
tags = {'heldout',1.0; 'x2amp',2.0};
for k = 1:2
    Yt = ogpi_truth_data(m,cfg,cfg.theta_nom,Ah*tags{k,2},'off',OFF);
    Yp = ogpi_model_output(m,cfg,th,Ah*tags{k,2},ALL,'off',OFF);
    out.(tags{k,1}) = norm(Yp(:)-Yt(:))/norm(Yt(:));
    out.([tags{k,1} '_unmeasured']) = norm(reshape(Yp(UNM,:)-Yt(UNM,:),[],1))/norm(reshape(Yt(UNM,:),[],1));
end
end
