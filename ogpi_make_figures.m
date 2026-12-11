function ogpi_make_figures(outdir)
%OGPI_MAKE_FIGURES  Draw the paper figures from results/E1..E5.mat (whichever exist). PNG (300 dpi) and PDF.
if nargin < 1, outdir = fullfile(pwd,'figures'); end      % absolute path: exist('figures','dir') can match a folder on the MATLAB path
if ~isfolder(outdir), mkdir(outdir); end
col = [0.17 0.42 0.69; 0.78 0.25 0.20; 0.18 0.62 0.35; 0.55 0.35 0.75; 0.85 0.55 0.10];
set(0,'defaultaxesfontsize',11,'defaultlinelinewidth',1.6);
pn = {'ln s_c','ln s_b','ln \kappa','ln F_y','ln \xi'};
% ---------------------------------------------------------------- E1
if exist('results/E1.mat','file')
    S = load('results/E1.mat'); o = S.out; a = find(o.nbws==2,1); rho = o.rhos;
    f = figure('visible','off','position',[100 100 1000 420]);
    subplot(1,2,1); hold on;
    for k = 1:5, loglog(rho,squeeze(o.sd(a,:,k)),'-o','color',col(k,:),'markerfacecolor',col(k,:),'markersize',4); end
    set(gca,'xscale','log','yscale','log'); grid on; xlabel('activation ratio \rho = peak joint force / F_y'); ylabel('Cramer-Rao std of log-parameter');
    yl = ylim; plot([1 1],yl,'k--'); legend([pn,{'\rho = 1'}],'location','southwest'); title('(a) Identifiability versus slip activation (n = 2)');
    subplot(1,2,2); hold on; % conditional std of F_y with predicted exponent
    for ib = 1:numel(o.nbws)
        n = o.nbws(ib); loglog(rho,o.sd_cond_Fy(ib,:),'-s','color',col(ib,:),'markerfacecolor',col(ib,:),'markersize',4);
        r0 = rho(2); y0 = o.sd_cond_Fy(ib,2); rr = rho(1:4);
        loglog(rr,y0*(rr/r0).^(-n),':','color',col(ib,:));
    end
    set(gca,'xscale','log','yscale','log'); grid on; xlabel('activation ratio \rho'); ylabel('std(ln F_y), other parameters known');
    legend({'n = 2','prediction \rho^{-2}','n = 4','prediction \rho^{-4}'},'location','southwest'); title('(b) Predicted scaling of the slip-load information');
    print(f,fullfile(outdir,'fig_E1_identifiability'),'-dpng','-r300'); print(f,fullfile(outdir,'fig_E1_identifiability'),'-dpdf'); close(f);
    f = figure('visible','off','position',[100 100 520 420]); hold on;
    ev = zeros(numel(rho),5);
    for b = 1:numel(rho), Fs = squeeze(sum(o.F(a,b,[1 5 9 11 7],:,:),3)); ev(b,:) = sort(eig(0.5*(Fs+Fs')),'descend')'/trace(Fs); end
    for k = 1:5, loglog(rho,ev(:,k),'-o','color',col(k,:),'markerfacecolor',col(k,:),'markersize',4); end
    set(gca,'xscale','log','yscale','log'); grid on; xlabel('activation ratio \rho'); ylabel('normalised FIM eigenvalues'); title('Rank collapse in the stick regime');
    print(f,fullfile(outdir,'fig_E1_spectrum'),'-dpng','-r300'); close(f);
end
% ---------------------------------------------------------------- E2
if exist('results/E2.mat','file')
    S = load('results/E2.mat'); res = S.res; rhos = S.rhos; cfg = ogpi_config();
    f = figure('visible','off','position',[100 100 1100 420]);
    for r = 1:numel(rhos)
        subplot(1,numel(rhos),r); hold on;
        for c = 1:2
            sel = [res.cls]==c & [res.rho]==rhos(r); Th = vertcat(res(sel).theta); err = Th - ones(size(Th,1),1)*cfg.theta_nom;
            mu = mean(err,1); sd = std(err,0,1);
            errorbar((1:5)+0.12*(c-1.5),mu,sd,'o','color',col(c,:),'markerfacecolor',col(c,:));
        end
        plot([0.5 5.5],[0 0],'k:'); set(gca,'xtick',1:5,'xticklabel',pn); ylim([-0.6 0.6]); grid on;
        title(sprintf('\\rho = %.1f',rhos(r))); if r==1, ylabel('error of log-parameter (mean \pm std)'); legend({'hysteretic (H)','linear (L)'},'location','northwest'); end
    end
    print(f,fullfile(outdir,'fig_E2_parameter_errors'),'-dpng','-r300'); close(f);
    f = figure('visible','off','position',[100 100 700 420]); hold on; w = 0.35;
    for r = 1:numel(rhos)
        for c = 1:2
            sel = [res.cls]==c & [res.rho]==rhos(r);
            bar(r+(c-1.5)*w/1.0*1.0,median([res(sel).x2amp]),w,'facecolor',col(c,:));
        end
    end
    set(gca,'yscale','log','xtick',1:numel(rhos),'xticklabel',arrayfun(@(x) sprintf('\\rho = %.1f',x),rhos,'uniformoutput',false)); grid on;
    ylabel('median relative error on a 2\times-amplitude record'); legend({'H','L'},'location','northwest');
    print(f,fullfile(outdir,'fig_E2_extrapolation'),'-dpng','-r300'); close(f);
end
% ---------------------------------------------------------------- E3
if exist('results/E3.mat','file')
    S = load('results/E3.mat'); res = S.res;
    f = figure('visible','off','position',[100 100 520 480]); hold on;
    mk = {'o','s'}; rl = unique([res.rho]);
    for i = 1:numel(res)
        k = find(rl==res(i).rho);
        loglog(abs(res(i).act),abs(res(i).pred),mk{k},'color',col(k,:),'markerfacecolor',col(k,:));
    end
    set(gca,'xscale','log','yscale','log'); lim = [1e-5 1]; plot(lim,lim,'k--'); xlim(lim); ylim(lim); grid on;
    xlabel('actual |bias| of the least-squares estimate'); ylabel('|bias| predicted by (J^T J)^{-1} J^T \Delta y');
    legend(arrayfun(@(x) sprintf('\\rho = %.2f',x),rl,'uniformoutput',false),'location','southeast'); title('First-order bias formula under an omitted boundary');
    print(f,fullfile(outdir,'fig_E3_bias'),'-dpng','-r300'); close(f);
end
% ---------------------------------------------------------------- E4
if exist('results/E4.mat','file')
    S = load('results/E4.mat'); res = S.res;
    f = figure('visible','off','position',[100 100 700 420]); hold on;
    sel = [res.k]==3; r3 = res(sel); x = 1:numel(r3);
    semilogy(x,[r3.sd_greedy],'-o','color',col(1,:),'markerfacecolor',col(1,:)); 
    semilogy(x,[r3.sd_random_median],'-s','color',col(2,:),'markerfacecolor',col(2,:));
    set(gca,'yscale','log','xtick',x,'xticklabel',arrayfun(@(r) sprintf('%.2f',r.rho),r3,'uniformoutput',false)); grid on;
    xlabel('activation ratio \rho'); ylabel('std(ln F_y), 3 sensors'); legend({'D-optimal (greedy = exhaustive)','median of all 3-sensor layouts'},'location','northeast');
    print(f,fullfile(outdir,'fig_E4_sensors'),'-dpng','-r300'); close(f);
end
% ---------------------------------------------------------------- E5
if exist('results/E5.mat','file')
    S = load('results/E5.mat'); res = S.res; names = {'simultaneous','staged'};
    f = figure('visible','off','position',[100 100 700 420]);
    subplot(1,2,1); sr = zeros(1,2);
    for mth = 1:2, sel = [res.method]==mth; E = vertcat(res(sel).err); sr(mth) = mean(max(abs(E),[],2)<0.05); end
    bar(sr,'facecolor',col(1,:)); set(gca,'xticklabel',names); ylim([0 1.05]); ylabel('success rate (all |ln err| < 0.05)'); grid on;
    subplot(1,2,2); hold on;
    for mth = 1:2, sel = [res.method]==mth; plot(mth+0.05*randn(1,sum(sel)),[res(sel).cost_equiv_sims],'o','color',col(mth,:)); end
    set(gca,'xtick',1:2,'xticklabel',names); ylabel('cost (full-record simulation equivalents)'); grid on;
    print(f,fullfile(outdir,'fig_E5_staged'),'-dpng','-r300'); close(f);
end
fprintf('Figures written to %s\n',outdir);
end
