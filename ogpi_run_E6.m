function res = ogpi_run_E6(rhos)
%OGPI_RUN_E6  Data-driven regime detection: MAC clustering of the deviatoric (joint-induced) response.
%   Idea adapted from the component-oriented decomposition and MAC-based clustering of local bases of
%   Vlachas (ETH Zurich, 2024, doctoral thesis, Ch. 3).  The response of the lattice is split into a global linear part
%   (monolithic twin whose joints never slip, F_y -> 1e7 N) and a deviatoric part  D = Y_nonlinear - Y_linear  that is
%   caused by the joints only.  For every activation ratio rho the two dominant left singular vectors of D span a
%   deviatoric subspace; subspaces are compared with a subspace MAC (mean squared principal cosine) and grouped by
%   k-medoids (k = 3, exhaustive).  The boundary found this way is compared with the Fisher-information transition of E1.
%   Noise-free, simulation only.  Saves results/E6.mat.
cfg = ogpi_config(); m = ogpi_build_model();
if nargin < 1 || isempty(rhos), rhos = [0.1 0.2 0.35 0.5 0.75 1.0 1.5 2.0 4.0 8.0]; end
n = numel(rhos); out = 1:m.ndof;
th = cfg.theta_nom; thl = th; thl(4) = log(1e7);
U = cell(n,1); dev = zeros(n,1); shr = zeros(n,4);
for i = 1:n
    A  = ogpi_amplitude(m,cfg,rhos(i));
    Yn = ogpi_model_output(m,cfg,th, A,out);
    Yl = ogpi_model_output(m,cfg,thl,A,out);
    D  = Yn - Yl;
    [u,s,~] = svd(D,'econ'); sv = diag(s);
    U{i} = u(:,1:2); dev(i) = norm(D,'fro')/norm(Yn,'fro'); shr(i,:) = (sv(1:4)/sum(sv))';
    fprintf('rho=%5.2f  ||dev||/||y|| = %.3e   sv share %s\n',rhos(i),dev(i),mat2str(round(shr(i,:),3)));
end
MAC = zeros(n);
for i = 1:n, for j = 1:n
    c = svd(U{i}'*U{j}); MAC(i,j) = mean(c.^2);
end, end
fprintf('\nMAC between dominant deviatoric subspaces:\n      '); fprintf('%5.2f ',rhos); fprintf('\n');
for i = 1:n, fprintf('%5.2f ',rhos(i)); fprintf('%5.2f ',MAC(i,:)); fprintf('\n'); end
Dm = 1 - MAC; C = nchoosek(1:n,3); bestc = inf; med = []; lab = [];
for q = 1:size(C,1)
    [dmin,l] = min(Dm(:,C(q,:)),[],2); c = sum(dmin);
    if c < bestc, bestc = c; med = C(q,:); lab = l; end
end
fprintf('\nk-medoids (k=3): medoids rho = %s\n',mat2str(rhos(med)));
for k = 1:3, fprintf('  cluster %d: rho = %s\n',k,mat2str(rhos(lab==k))); end
res = struct('rhos',rhos,'MAC',MAC,'dev',dev,'labels',lab,'medoids',rhos(med),'sv_share',shr);
if ~exist('results','dir'), mkdir('results'); end
save('-v7','results/E6.mat','res');
end
