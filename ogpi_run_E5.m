function res = ogpi_run_E5(nst)
%OGPI_RUN_E5  Regime-guided staged identification versus simultaneous 5-parameter fitting from random starting guesses.
%   Record: amplitude ramps from rho = 0.3 (stick) to rho = 3 (slip) between 1.8 s and 2.2 s.  Stage 1 fits only the
%   identifiable subset (s_c, series stiffness, xi) on the stick segment [0,2] s; stage 2 fits all parameters on the full
%   record starting from the stage-1 result.  Saves results/E5.mat.
cfg = ogpi_config(); m = ogpi_build_model();
if nargin < 1, nst = 30; end
S5 = [1 5 9 11 7]'; T1 = 2.0;
A_LO = ogpi_amplitude(m,cfg,0.3); A_HI = ogpi_amplitude(m,cfg,3.0);
agf = @(t) ogpi_ramp_ag(t,A_LO,A_HI);
res = struct('method',{},'seed',{},'err',{},'cost',{},'cost_equiv_sims',{});
for method = 1:2
    for seed = 0:nst-1
        rng(5000+seed);
        th0 = cfg.theta_nom + (2*(rand(1,5)>0.5)-1).*(0.3+0.7*rand(1,5));
        th0 = min(max(th0,cfg.lo),cfg.hi);
        Yc = ogpi_truth_data(m,cfg,cfg.theta_nom,1.0,'ag_fun',agf); sig = ogpi_noise_sigma(Yc,cfg.noise); sig = sig(1);
        Yd = Yc + sig*randn(size(Yc)); Yd = Yd(S5,:);
        nsim_total = 0; thA = th0;
        if method == 2
            Yc1 = ogpi_truth_data(m,cfg,cfg.theta_nom,1.0,'ag_fun',agf,'T',T1);
            rng(9000+seed); Yd1 = Yc1 + sig*randn(size(Yc1)); Yd1 = Yd1(S5,:);
            base = th0; base(3) = log(1e3); base(4) = log(1e6);
            r1 = @(th) reshape((ogpi_model_output(m,cfg,th,1.0,S5,'ag_fun',agf,'T',T1)-Yd1)/sig,[],1);
            [th1,~,ns1] = ogpi_lm_fit(r1,base,[1 2 5],cfg,40);
            nsim_total = ns1*(T1/cfg.T);
            kap0 = exp(th0(3)); sb_eff = exp(th1(2))*1e3/(1+1e3); sb_new = sb_eff*(1+kap0)/kap0;
            thA = th0; thA(1) = th1(1); thA(2) = log(sb_new); thA(5) = th1(5);
        end
        r2 = @(th) reshape((ogpi_model_output(m,cfg,th,1.0,S5,'ag_fun',agf)-Yd)/sig,[],1);
        [th,cost,ns2] = ogpi_lm_fit(r2,thA,1:5,cfg,60);
        nsim_total = nsim_total + ns2;
        res(end+1) = struct('method',method,'seed',seed,'err',th-cfg.theta_nom,'cost',cost,'cost_equiv_sims',nsim_total); %#ok<AGROW>
        fprintf('E5: method %d seed %d done (cost %.0f)\n',method,seed,cost);
    end
end
if ~exist('results','dir'), mkdir('results'); end
save('-v7','results/E5.mat','res');
names = {'simultaneous','staged'};
for method = 1:2
    sel = [res.method]==method; E = vertcat(res(sel).err); C = [res(sel).cost];
    fprintf('%-12s: success (all |ln err|<0.05) %d/%d; median cost-equivalent sims %.0f; median final cost %.0f\n',...
        names{method},sum(max(abs(E),[],2)<0.05),sum(sel),median([res(sel).cost_equiv_sims]),median(C));
end
end
