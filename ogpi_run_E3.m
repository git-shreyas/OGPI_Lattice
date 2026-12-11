function res = ogpi_run_E3(kbds,rhos)
%OGPI_RUN_E3  Model-form error: first-order bias formula versus actual least-squares bias.
%   Truth includes horizontal boundary springs (conductor-like) at the two top nodes; the identified model omits them.
%   Data and model use the same time step, so the only model error is the omitted springs.
%   Predicted bias  b = (Jw'*Jw)^{-1} Jw' dy_w,  bound ||b|| <= ||dy_w|| / sigma_min(Jw).   Saves results/E3.mat.
cfg = ogpi_config(); m = ogpi_build_model();
if nargin < 1 || isempty(kbds), kbds = [1e2 1e3 3e3 1e4 3e4]; end
if nargin < 2 || isempty(rhos), rhos = [0.75 2.0]; end
S5 = [1 5 9 11 7]'; res = struct('rho',{},'kbd',{},'pred',{},'act',{},'dy_norm',{},'smin',{},'bound',{});
for r = 1:numel(rhos)
    for k = 1:numel(kbds)
        rho = rhos(r); kbd = kbds(k); A = ogpi_amplitude(m,cfg,rho);
        bnd = [9 kbd; 11 kbd];                              % 1-based DOFs: top-left x and top-right x
        y_b = ogpi_model_output(m,cfg,cfg.theta_nom,A,S5,'boundary',bnd);
        y_0 = ogpi_model_output(m,cfg,cfg.theta_nom,A,S5);
        Yfull = ogpi_model_output(m,cfg,cfg.theta_nom,A,(1:m.ndof)');
        sig = ogpi_noise_sigma(Yfull,cfg.noise); sig = sig(1);
        f = @(th) ogpi_model_output(m,cfg,th,A,S5);
        J = ogpi_jac_fd(f,cfg.theta_nom,1:5)/sig;
        dy = reshape((y_b-y_0)/sig,[],1);
        pred = (J'*J)\(J'*dy);
        sv = svd(J);
        resid = @(th) reshape((ogpi_model_output(m,cfg,th,A,S5)-y_b)/sig,[],1);
        th = ogpi_lm_fit(resid,cfg.theta_nom,1:5,cfg,60);
        res(end+1) = struct('rho',rho,'kbd',kbd,'pred',pred','act',th-cfg.theta_nom,'dy_norm',norm(dy),'smin',min(sv),'bound',norm(dy)/min(sv)); %#ok<AGROW>
        fprintf('rho=%.2f kbd=%.0e: |pred|=%.3e |actual|=%.3e rel.dev=%.3f\n',rho,kbd,norm(pred),norm(res(end).act),norm(pred'-res(end).act)/norm(res(end).act));
    end
end
if ~exist('results','dir'), mkdir('results'); end
save('-v7','results/E3.mat','res');
end
