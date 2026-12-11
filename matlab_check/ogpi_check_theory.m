function ogpi_check_theory()
%OGPI_CHECK_THEORY  MATLAB cross-check of Proposition 3 / Corollary 1 and of the sum rule and weights of
%   Proposition 4 (12-DOF lattice, layout S5, 3% noise). Compare with the Python twin (theory_B.py, theory_C-type
%   lattice reference in theory_C_lattice_ref.py).
m = ogpi_build_model(); LAY = [1 5 9 11 7]; out = (1:m.ndof)';
cases = [2 0.1 2; 4 0.2 4; -1 0.1 1];                       % law, rho, m
fprintf('\n== Proposition 3 / Corollary 1 (lattice, S5) ==\n');
for e = [1e-3 1e-6]
    cfg = ogpi_config(); cfg.eps_s = e;
    for c = 1:3
        law = cases(c,1); rho = cases(c,2); mm = cases(c,3);
        A = ogpi_amplitude(m,cfg,rho);
        [F,sig,y0] = ogpi_channel_info(m,cfg,cfg.theta_nom,A,'nbw',law);
        thl = cfg.theta_nom; thl(4) = log(1e7);
        f = @(th) ogpi_model_output(m,cfg,th,A,out,'nbw',law);
        ylin = f(thl); D = y0(LAY,:)-ylin(LAY,:); nt = size(y0,2);
        J = ogpi_jac_fd(f,thl,[1 2 5]);
        rows = reshape(LAY(:)+(0:nt-1)*m.ndof,[],1); Js = J(rows,:);
        [Q,~] = qr(Js,0); d = D(:); dp = d-Q*(Q'*d); s = sig(LAY(1)); lam = (dp'*dp)/s^2;
        FS = squeeze(sum(F(LAY,:,:),1)); i4 = [1 2 4 5]; C4 = inv(FS(i4,i4)); Ik = 1/C4(3,3);
        kap = exp(cfg.theta_nom(3)); v = [0 -1/(1+kap) 1 0 0]'; eF = [0 0 0 1 0]';
        Fff = eF'*FS*eF; Fvv = v'*FS*v; Ffv = eF'*FS*v;
        fprintf('eps=%g law=%+g rho=%.1f: lambda=%.5e  I_kappa=%.5e  m^2*lambda/I_kappa=%.4f  corr=%.5f  Fvv/Fff=%.4f  ||PD||/||D||=%.4f\n', ...
            e,law,rho,lam,Ik,mm^2*lam/Ik,Ffv/sqrt(Fff*Fvv),Fvv/Fff,norm(dp)/norm(d));
    end
end
fprintf('\n== Proposition 4: sum rule and weights (lattice, S5, Bouc-Wen n=2, rho=2) ==\n');
cfg = ogpi_config(); law = 2; A = ogpi_amplitude(m,cfg,2.0); nj = nnz(m.isj); h = 1e-3;
Se = [];
for k = 1:nj
    fp = ones(nj,1); fm = fp; fp(k) = exp(h); fm(k) = exp(-h);
    Yp = sim_fy(m,cfg,cfg.theta_nom,A,law,fp); Ym = sim_fy(m,cfg,cfg.theta_nom,A,law,fm);
    dY = (Yp(LAY,:)-Ym(LAY,:))/(2*h); Se(:,k) = dY(:);
end
d = zeros(1,5); d(4) = h;
sF = (ogpi_model_output(m,cfg,cfg.theta_nom+d,A,LAY,'nbw',law)-ogpi_model_output(m,cfg,cfg.theta_nom-d,A,LAY,'nbw',law))/(2*h); sF = sF(:);
w = Se'*sF/(sF'*sF);
fprintf('sum-rule error ||sum_e s_e - s_F||/||s_F|| = %.3e,  sum(w) = %.6f\n', norm(sum(Se,2)-sF)/norm(sF), sum(w));
fprintf('weights w_e (joint bars in bar order): %s\n', sprintf('%.4f ', w));
end

function Y = sim_fy(m,cfg,theta,A,law,fyj)
% Forward simulation with one slip load per joint bar (fyj = factors on the common F_y).
[kb,kj,Fy,xi] = ogpi_params(m,theta); Fyv = Fy*fyj(:); nd = m.ndof;
st0.dj = zeros(m.nb,1); st0.z = st0.dj; st0.dl = st0.dj;
[~,Kd] = ogpi_assemble(zeros(nd,1),m,kb,kj,Fyv,cfg,st0,false,law);
C = ogpi_rayleigh(Kd,m.M,xi);
dt = cfg.dt_fit; t = (0:round(cfg.T/dt))'*dt; ag = ogpi_excitation(t,A,0);
Ys = ogpi_newmark(m,cfg,kb,kj,Fyv,law,C,zeros(0,1),zeros(0,1),ag,dt,(1:nd)',false,zeros(2*nd+3*m.nb,1));
Y = ogpi_measure(Ys,round(1/cfg.fs/dt),cfg);
end
