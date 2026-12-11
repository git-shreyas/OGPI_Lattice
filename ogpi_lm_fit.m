function [th,cost,nsim,it_used] = ogpi_lm_fit(resid,theta0,free,cfg,maxit,lam0,h,tol)
%OGPI_LM_FIT  Levenberg-Marquardt in log-parameter space with box bounds and forward-difference Jacobian.
if nargin < 5, maxit = 40; end
if nargin < 6, lam0 = 1e-2; end
if nargin < 7, h = 1e-3; end
if nargin < 8, tol = 1e-6; end
th = theta0(:)'; free = free(:)';
r = resid(th); cost = 0.5*(r'*r); lam = lam0; nsim = 1; it_used = 0;
for it = 1:maxit
    J = zeros(numel(r),numel(free));
    for j = 1:numel(free)
        d = zeros(size(th)); d(free(j)) = h;
        J(:,j) = (resid(th+d)-r)/h; nsim = nsim + 1;
    end
    g = J'*r; Hm = J'*J;
    improved = false; rel = 0;
    for tr = 1:8
        step = -((Hm + lam*diag(max(diag(Hm),1e-12)))\g);
        step = min(max(step,-1.0),1.0);
        thn = th; thn(free) = min(max(th(free)+step',cfg.lo(free)),cfg.hi(free));
        rn = resid(thn); nsim = nsim + 1; cn = 0.5*(rn'*rn);
        if cn < cost
            rel = (cost-cn)/max(cost,1e-30);
            th = thn; r = rn; cost = cn; lam = max(lam/3,1e-9); improved = true; break;
        end
        lam = lam*4;
    end
    it_used = it;
    if ~improved || rel < tol, break; end
end
end
