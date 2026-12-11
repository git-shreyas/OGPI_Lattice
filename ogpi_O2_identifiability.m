function res = ogpi_O2_identifiability(rhos,nbws,varargin)
%OGPI_O2_IDENTIFIABILITY  Objective O2: regime-dependent identifiability of friction-type joints.
%   res = ogpi_O2_identifiability(rhos, nbws, 'reuse',true, 'plot',true, 'taus',[0.1 0.03 0.01])
%   Verdicts: C1 stick degeneracy (nullity 2: e_Fy and (-1/(1+kappa),1) in (ln s_b, ln kappa)),
%             C2 scaling law std(ln F_y | others known) ~ rho^(-n),
%             C3 MAC boundary (response only) lies inside the Fisher-information boundary bracket.
%   Heavy steps are read from results/E1.mat and results/E6.mat when their grids match (option 'reuse').
%   Simulation only; one Bouc-Wen joint law and one 12-DOF lattice.
cfg = ogpi_config(); m = ogpi_build_model();
if nargin < 1 || isempty(rhos), rhos = [0.1 0.2 0.35 0.5 0.75 1.0 1.5 2.0 4.0 8.0]; end
if nargin < 2 || isempty(nbws), nbws = [2 4]; end
opt = struct('reuse',true,'plot',~exist('OCTAVE_VERSION','builtin'),'taus',[0.1 0.03 0.01],'tol_null',1e-8,'tol_align',0.1,'win',[0.1 0.75]);
for i = 1:2:numel(varargin), opt.(varargin{i}) = varargin{i+1}; end
lay = [1 5 9 11 7];                                  % sensor layout S5 (1-based DOFs)
nr = numel(rhos); nn = numel(nbws); kap = exp(cfg.theta_nom(3));

% ---- steps 1-7: per-channel Fisher information F(n,rho,channel,5,5) -------------------------------------------------
F = [];
if opt.reuse && exist('results/E1.mat','file')
    S = load('results/E1.mat'); o = S.out;
    if isequal(size(o.rhos),size(rhos)) && all(abs(o.rhos(:)-rhos(:))<1e-12) && isequal(size(o.nbws),size(nbws)) && all(o.nbws(:)==nbws(:))
        F = o.F; fprintf('O2: Fisher information read from results/E1.mat\n');
    end
end
if isempty(F)
    F = zeros(nn,nr,m.ndof,5,5);
    for a = 1:nn, for b = 1:nr
        A = ogpi_amplitude(m,cfg,rhos(b));
        F(a,b,:,:,:) = ogpi_channel_info(m,cfg,cfg.theta_nom,A,'nbw',nbws(a));
        fprintf('O2: n=%g rho=%.2f done\n',nbws(a),rhos(b));
    end, end
end

% ---- steps 8-9: spectrum, nullity, CRLB, conditional std ---------------------------------------------------------
sd = zeros(nn,nr,5); sdc = zeros(nn,nr); nullity = zeros(nn,nr); lam = zeros(nn,nr,5);
for a = 1:nn, for b = 1:nr
    Fs = squeeze(sum(F(a,b,lay,:,:),3)); Fs = 0.5*(Fs+Fs');
    [s,~] = ogpi_crlb(Fs); sd(a,b,:) = s; sdc(a,b) = 1/sqrt(Fs(4,4));
    ev = sort(real(eig(Fs))); lam(a,b,:) = ev; nullity(a,b) = sum(ev < opt.tol_null*ev(end));
end, end

% ---- step 10 (C1): alignment of the two lowest-eigenvalue directions with the predicted null directions -----------
a2 = find(nbws == 2,1); if isempty(a2), a2 = 1; end
Fs = squeeze(sum(F(a2,1,lay,:,:),3)); Fs = 0.5*(Fs+Fs'); [V,D] = eig(Fs); [~,io] = sort(real(diag(D))); V = V(:,io);
P0 = V(:,1:2)*V(:,1:2)';
wF = [0 0 0 1 0]'; wv = [0 -1/(1+kap) 1 0 0]';
eF = norm((eye(5)-P0)*wF)/norm(wF); ev_ = norm((eye(5)-P0)*wv)/norm(wv);
C1 = (eF < opt.tol_align) && (ev_ < opt.tol_align) && (nullity(a2,1) >= 2);

% ---- step 11 (C2): slope of log sd(ln F_y | others known) versus log rho on the window ------------------------------
w = rhos >= opt.win(1)-1e-12 & rhos <= opt.win(2)+1e-12; slope = zeros(nn,1); se = zeros(nn,1); C2 = false(nn,1);
for a = 1:nn
    x = log(rhos(w))'; y = log(sdc(a,w))'; X = [x ones(size(x))]; bb = X\y; r = y - X*bb;
    s2 = sum(r.^2)/max(numel(x)-2,1); Cv = s2*inv(X'*X); slope(a) = bb(1); se(a) = sqrt(Cv(1,1));
    C2(a) = abs(slope(a) + mlead(nbws(a))) <= 0.7;
end
C2ci = abs(slope + arrayfun(@mlead,nbws(:))) <= 2*se;                 % stricter statistical statement, reported separately

% ---- step 12: Fisher-information boundary  rho_F(tau) -------------------------------------------------------------
rF = nan(nn,numel(opt.taus));
for a = 1:nn, for t = 1:numel(opt.taus)
    i = find(sd(a,:,4) < opt.taus(t),1);
    if ~isempty(i) && i > 1, rF(a,t) = sqrt(rhos(i-1)*rhos(i)); elseif ~isempty(i), rF(a,t) = rhos(1); end
end, end

% ---- steps 13-15 (C3): MAC boundary from the deviatoric response (E6), compared with the bracket ---------------------
r6 = [];
if opt.reuse && exist('results/E6.mat','file')
    S = load('results/E6.mat'); if isequal(size(S.res.rhos),size(rhos)) && all(abs(S.res.rhos(:)-rhos(:))<1e-12), r6 = S.res; fprintf('O2: MAC result read from results/E6.mat\n'); end
end
if isempty(r6), r6 = ogpi_run_E6(rhos); end
lab = r6.labels(:)'; isl = find(lab == lab(end)); f1 = min(isl);
if f1 > 1, rMAC = sqrt(rhos(f1-1)*rhos(f1)); else, rMAC = rhos(1); end
lo = rF(a2,1); hi = rF(a2,end);
C3 = ~isnan(lo) && ~isnan(hi) && rMAC >= min(lo,hi)-1e-12 && rMAC <= max(lo,hi)+1e-12;

% ---- report ----------------------------------------------------------------------------------------------------------
fprintf('\n===== O2: regime-dependent identifiability =====\n');
fprintf('C1 stick degeneracy (rho=%.2f, n=%g): nullity=%d, misalignment e_Fy=%.3g, v=%.3g, tol %.2g  ->  %s\n',rhos(1),nbws(a2),nullity(a2,1),eF,ev_,opt.tol_align,pf(C1));
for a = 1:nn
    fprintf('C2 n=%g: slope on rho in [%.2f,%.2f] = %.2f +/- %.2f (95%% ~ 2se), predicted %.0f  ->  leading-order tolerance 0.7: %s ; within 2se: %s\n', ...
        nbws(a),opt.win(1),opt.win(2),slope(a),2*se(a),-mlead(nbws(a)),pf(C2(a)),pf(C2ci(a)));
end
fprintf('Fisher boundary rho_F(tau), n=%g:',nbws(a2)); for t = 1:numel(opt.taus), fprintf('  tau=%.2g: %.3g',opt.taus(t),rF(a2,t)); end, fprintf('\n');
fprintf('MAC boundary (response only): %.3g;  bracket [%.3g, %.3g]\n',rMAC,min(lo,hi),max(lo,hi));
fprintf('C3 MAC boundary inside Fisher bracket  ->  %s\n',pf(C3));
fprintf('std(ln F_y) CRLB vs rho (n=%g): ',nbws(a2)); fprintf(' %.2e',sd(a2,:,4)); fprintf('\n');

res = struct('rhos',rhos,'nbws',nbws,'sd',sd,'sd_cond_Fy',sdc,'nullity',nullity,'eig',lam,'align_eF',eF,'align_v',ev_, ...
    'slope',slope,'slope_se',se,'rho_F',rF,'taus',opt.taus,'rho_MAC',rMAC,'C1',C1,'C2',C2,'C2_within_2se',C2ci,'C3',C3);
if ~exist('results','dir'), mkdir('results'); end
save('-v7','results/O2.mat','res');
if opt.plot
    figure('Name','O2'); subplot(1,2,1);
    loglog(rhos,squeeze(sd(a2,:,:)),'o-'); xlabel('\rho'); ylabel('CRLB std (log-parameter)'); legend(cfg.pnames,'Location','southwest'); grid on; title('O2: identifiability vs regime');
    hold on; yl = ylim; plot([rMAC rMAC],yl,'k--','HandleVisibility','off'); hold off
    subplot(1,2,2); loglog(rhos,sdc','o-'); hold on; xlabel('\rho'); ylabel('std(ln F_y | others known)'); grid on; title('O2: scaling law');
    legend(arrayfun(@(n) sprintf('n=%g',n),nbws,'UniformOutput',false),'Location','southwest');
end
end

function m = mlead(n)
%MLEAD  order of the leading pre-yield nonlinearity: n for Bouc-Wen (n>0), 1 for Dahl (n<0)
if n > 0, m = n; else, m = 1; end
end

function s = pf(b)
if b, s = 'PASS'; else, s = 'FAIL'; end
end

