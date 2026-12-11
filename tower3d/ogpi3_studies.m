function R = ogpi3_studies(which)
%OGPI3_STUDIES  3D transmission-tower studies with the operator formulation (Bouc-Wen n = 2 unless stated).
%   S0 modes; S1 direction of excitation at rho = 2; S2 slip-load identifiability vs rho (phi = 0);
%   S3 identifiability of the slip loads of the four faces for phi = 0, 45, 90 deg and for two records (0 + 90 deg).
%   Sensors: x,y at corner C (+,+) at 12, 21, 30 m and at corner A (-,-) at 30 m (8 channels); noise 3% of their rms.
if nargin < 1, which = 0:3; end
cfg = ogpi_config(); cfg.T = 6.0; dt = 1e-3; m = ogpi3_build_tower(); law = 2; th0 = cfg.theta_nom;
node = @(l,k) 4*(l-1)+k; dof = @(nd,q) m.dofmap(nd,q);
OUT = [dof(node(4,3),1) dof(node(4,3),2) dof(node(6,3),1) dof(node(6,3),2) dof(node(9,3),1) dof(node(9,3),2) dof(node(9,1),1) dof(node(9,1),2)]';
meas = @(Y) ogpi_measure(Y,round(1/cfg.fs/dt),cfg);
R = struct(); fprintf('3D tower: %d DOF, %d members, %d slip joints, steel %.0f kg, T = %.1f s, dt = %.0e s\n', m.ndof, m.nb, nnz(m.isj), m.steel_mass, cfg.T, dt);
if any(which == 0)
    [kb,kj,Fy] = ogpi_params(m,th0); st.dj = zeros(m.nb,1); st.z = st.dj; st.dl = st.dj;
    [~,K0] = ogpi3_assemble(zeros(m.ndof,1),m,kb,kj,Fy*ones(m.nb,1),cfg,st,false,law); K0 = full(K0);
    [V,W] = eig(K0,diag(m.M)); [w2,o] = sort(diag(W)); V = V(:,o); fr = sqrt(w2)/2/pi;
    X = m.X(5:end,:); rz = zeros(m.ndof,1); rz(1:3:end) = -X(:,2); rz(2:3:end) = X(:,1);
    fprintf('\n== S0 modes ==\n');
    for k = 1:6
        ph = V(:,k); den = sum(m.M.*ph.^2);
        px = sum(m.M(1:3:end).*ph(1:3:end))^2/den/sum(m.M(1:3:end)); py = sum(m.M(2:3:end).*ph(2:3:end))^2/den/sum(m.M(2:3:end)); pt = sum(m.M.*rz.*ph)^2/den/sum(m.M.*rz.^2);
        fprintf('mode %d: %.3f Hz  mass x %.2f  y %.2f  torsion %.2f\n',k,fr(k),px,py,pt);
    end
    R.freqs = fr(1:6);
end
amp = @(rho,phi) amp3(m,cfg,th0,rho,phi,law);
if any(which == 1)
    fprintf('\n== S1 direction of excitation, rho = 2 ==\n'); phis = [0 22.5 45 67.5 90];
    for q = 1:numel(phis)
        phi = phis(q)*pi/180; A = amp(2,phi); tic; [~,in] = ogpi3_simulate(m,cfg,th0,dt,cfg.T,A,OUT,phi,law); tt = toc;
        r = in.Npk/in.Fy; s = zeros(1,4); s5 = s;
        for k = 1:4, jf = m.face==k; s(k) = nnz(r(jf) >= 0.8); s5(k) = max(r(jf)); end
        fprintf('phi=%5.1f: A=%.3f  faces (y-,x+,y+,x-) joints>=0.8Fy: %d %d %d %d   max N/Fy: %.2f %.2f %.2f %.2f   nfail %d  (%.0f s)\n', phis(q),A,s,s5,in.nfail,tt);
        R.S1(q,:) = [phis(q) A s s5];
    end
end
if any(which == 2)
    fprintf('\n== S2 slip-load identifiability vs rho (phi = 0, 5 parameters) ==\n'); rhos = [0.2 0.35 0.5 1 2];
    for q = 1:numel(rhos)
        A = amp(rhos(q),0); f = @(th) meas(ogpi3_simulate(m,cfg,th,dt,cfg.T,A,OUT,0,law)); tic;
        y0 = f(th0); sig = cfg.noise*sqrt(mean(y0(:).^2)); J = ogpi_jac_fd(f,th0,1:5)/sig; F = J'*J;
        Ci = inv(F); sd5 = sqrt(Ci(4,4)); C4 = inv(F([1 2 4 5],[1 2 4 5])); sdk = sqrt(C4(3,3)); sdc = 1/sqrt(F(4,4));
        fprintf('rho=%.2f: sd(lnFy) 5-par %.3e  kappa known %.3e  others known %.3e  (%.0f s)\n',rhos(q),sd5,sdk,sdc,toc);
        R.S2(q,:) = [rhos(q) sd5 sdk sdc];
    end
    pp = polyfit(log(R.S2(1:3,1)),log(R.S2(1:3,4)),1); fprintf('slope of sd(lnFy|others) on [0.2,0.5]: %.2f\n',pp(1));
end
if any(which == 3)
    fprintf('\n== S3 slip loads of the four faces (rho = 1.5 in the excitation direction; s_c, s_b, xi free; kappa known) ==\n');
    phis = [0 45 90]; h = 1e-3; Fsum = zeros(7);
    for q = 1:numel(phis)
        phi = phis(q)*pi/180; A = amp(1.5,phi); g = @(th,ff) meas(ogpi3_simulate(m,cfg,th,dt,cfg.T,A,OUT,phi,law,ff)); tic;
        y0 = g(th0,ones(m.nb,1)); sig = cfg.noise*sqrt(mean(y0(:).^2)); J = zeros(numel(y0),7);
        for k = 1:4
            fp = ones(m.nb,1); fm = fp; fp(m.face==k) = exp(h); fm(m.face==k) = exp(-h);
            J(:,k) = reshape(g(th0,fp)-g(th0,fm),[],1)/(2*h);
        end
        ii = [1 2 5];
        for k = 1:3, d = zeros(1,5); d(ii(k)) = h; J(:,4+k) = reshape(g(th0+d,ones(m.nb,1))-g(th0-d,ones(m.nb,1)),[],1)/(2*h); end
        F = (J/sig)'*(J/sig); Ci = inv(F); sd = sqrt(diag(Ci(1:4,1:4)))';
        if phis(q) == 0 || phis(q) == 90, Fsum = Fsum + F; end
        fprintf('phi=%4.0f: sd(ln F_y,face) y-: %.2e  x+: %.2e  y+: %.2e  x-: %.2e   (%.0f s)\n',phis(q),sd,toc);
        R.S3(q,:) = [phis(q) sd];
    end
    Ci = inv(Fsum); sd = sqrt(diag(Ci(1:4,1:4)))'; fprintf('two records (0 + 90 deg): %.2e %.2e %.2e %.2e\n',sd); R.S3(end+1,:) = [-1 sd];
end
end

function A = amp3(m,cfg,th,rho,phi,law)
thl = th; thl(4) = log(1e7); [~,in] = ogpi3_simulate(m,cfg,thl,0.0025,cfg.T,1.0,1,phi,law);
A = rho*exp(th(4))/max(in.Npk(m.isj));
end
