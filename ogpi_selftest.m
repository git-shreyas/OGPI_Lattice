function ok = ogpi_selftest(verbose)
%OGPI_SELFTEST  Verification suite. Reference numbers come from an independent Python (numba) implementation of the
%   same equations (Python 3.13, NumPy 2.5); a correct installation reproduces them to the stated tolerances.
%   Typical run time: about 1-2 minutes in MATLAB (a few minutes in Octave).
if nargin < 1, verbose = true; end
cfg = ogpi_config(); m = ogpi_build_model();
res = {};

% T1 natural frequencies of the elastic model
[kb,kj,Fy,xi] = ogpi_params(m,cfg.theta_nom);
st0.dj = zeros(m.nb,1); st0.z = zeros(m.nb,1); st0.dl = zeros(m.nb,1);
[~,K0] = ogpi_assemble(zeros(m.ndof,1),m,kb,kj,Fy,cfg,st0,false);
[~,fr] = ogpi_rayleigh(K0,m.M,xi);
fref = [4.953609 16.955738 19.370584 23.25394];
p = max(abs(fr(1:4)'-fref)./fref) < 1e-5;
res{end+1} = {'T1 natural frequencies [Hz] vs reference', p, sprintf('f1=%.6f f2=%.6f',fr(1),fr(2))};

% T2 tangent consistency (finite differences of the assembled force, elastic regime)
u0 = 1e-6*sin((1:m.ndof)'*1.7); h = 1e-10; Kfd = zeros(m.ndof);   % elastic regime: joint deformation << yield displacement
[~,K] = ogpi_assemble(u0,m,kb,kj,Fy,cfg,st0,false);
for j = 1:m.ndof
    d = zeros(m.ndof,1); d(j) = h;
    fp = ogpi_assemble(u0+d,m,kb,kj,Fy,cfg,st0,false); fm = ogpi_assemble(u0-d,m,kb,kj,Fy,cfg,st0,false);
    Kfd(:,j) = (fp-fm)/(2*h);
end
e = max(abs(K(:)-Kfd(:)))/max(abs(K(:)));
res{end+1} = {'T2 consistent tangent vs finite differences (elastic regime)', e < 1e-5, sprintf('rel.err=%.2e',e)};

% T3 local joint operator regression value
[N,dN,dj,z] = ogpi_joint_step(3e-4,0,0,5e7,2e8,15e3,0.05,2,1e-3);
p = abs(N-10450.135551411)/10450.1 < 1e-9 && abs(z-0.669485099)< 1e-8 && abs(dj-9.099728897e-05)/9.1e-5 < 1e-8;
res{end+1} = {'T3 local joint operator (N, dj, z) vs reference', p, sprintf('N=%.6f z=%.8f',N,z)};

% T4 quasi-static cycle: closed hysteresis loop dissipates energy, force bounded near the slip load
kbb = 5e7; kjj = 2e8; Fyy = 15e3; dlast = 0; djj = 0; zz = 0; ds = [linspace(0,6e-4,200), linspace(6e-4,-6e-4,400), linspace(-6e-4,0,200)];
Nh = zeros(size(ds));
for i = 1:numel(ds)
    [Nh(i),~,djj,zz] = ogpi_joint_local(ds(i),dlast,djj,zz,kbb,kjj,Fyy,cfg.alpha,cfg.nbw,cfg.eps_s,cfg.sub_frac); dlast = ds(i);
end
area = trapz(ds,Nh);          % integral over the closed cycle = dissipated energy per cycle
res{end+1} = {'T4 joint cycle: dissipation > 0 and |N| < 1.2 Fy', area > 0 && max(abs(Nh)) < 1.2*Fyy, sprintf('area=%.3f J, max|N|=%.0f N',area,max(abs(Nh)))};

% T5-T7 dynamic checks with slip active (A = 12 m/s^2 rms, T = 1 s)
A = 12.0; all12 = (1:m.ndof)';
Y = ogpi_model_output(m,cfg,cfg.theta_nom,A,all12,'T',1.0);
p = abs(norm(Y(:))-2.6765255953e+01)/26.77 < 1e-6 && abs(Y(4,51)-5.1370478178e-02) < 1e-8 && abs(Y(6,121)-2.2150994652e-01) < 1e-8;
res{end+1} = {'T5 filtered response regression (norm, two samples)', p, sprintf('norm=%.8f',norm(Y(:)))};
dts = [0.005 0.0025 0.00125 0.000625]; Ys = cell(1,4);
for i = 1:4
    Yd = ogpi_simulate(m,cfg,cfg.theta_nom,dts(i),1.0,A,all12);
    Ys{i} = ogpi_measure(Yd,round(0.005/dts(i)),cfg);
end
er = zeros(1,3); for i = 1:3, er(i) = norm(Ys{i}(:)-Ys{4}(:))/norm(Ys{4}(:)); end
eref = [3.295921e-02 9.020764e-03 1.981263e-03];
p = all(abs(er-eref)./eref < 1e-3) && all(er(1:2)./er(2:3) > 3.3);
res{end+1} = {'T6 second-order time-step convergence (errors vs reference)', p, sprintf('err=%.3e %.3e %.3e',er)};
[~,E] = ogpi_simulate(m,cfg,cfg.theta_nom,0.00125,1.0,A,all12,'energy',true);
bal = max(abs(E(6,:)))/max(E(3,:)); fh = E(5,end)/E(3,end);
p = bal < 2e-3 && abs(fh-0.2778) < 0.005 && min(diff(E(5,:)))/E(3,end) > -1e-3;
res{end+1} = {'T7 energy balance and hysteretic dissipation', p, sprintf('balance/Ein=%.2e, hyst share=%.1f%%',bal,100*fh)};

ok = true;
for i = 1:numel(res)
    pass = res{i}{2}; ok = ok && pass;
    if verbose, fprintf('%-62s %s   %s\n',res{i}{1},tern(pass,'PASS','FAIL'),res{i}{3}); end
end
if verbose, fprintf('\nOVERALL: %s\n',tern(ok,'ALL TESTS PASSED','SOME TESTS FAILED')); end
end

function s = tern(c,a,b)
if c, s = a; else, s = b; end
end
