function [Y,info] = ogpi3_simulate(m,cfg,theta,dt,T,A,outidx,phi,nbw,fyfac)
%OGPI3_SIMULATE  Nonlinear dynamic response of the 3D tower to horizontal ground acceleration at plan angle phi.
%   Newmark average acceleration with Newton iterations; returns total accelerations at outidx (unfiltered).
if nargin < 9 || isempty(nbw), nbw = cfg.nbw; end
if nargin < 10 || isempty(fyfac), fyfac = ones(m.nb,1); end
[kb,kj,Fy,xi] = ogpi_params(m,theta); Fyv = Fy*fyfac(:); n = m.ndof;
st.dj = zeros(m.nb,1); st.z = st.dj; st.dl = st.dj;
[~,K0] = ogpi3_assemble(zeros(n,1),m,kb,kj,Fyv,cfg,st,false,nbw);
[C,freqs] = ogpi_rayleigh(full(K0),m.M,xi); C = sparse(C);
r = zeros(n,1); r(1:3:end) = cos(phi); r(2:3:end) = sin(phi);
ns = round(T/dt); t = (0:ns)'*dt; ag = ogpi_excitation(t,A,0);
M = m.M; u = zeros(n,1); v = u; a = -r*ag(1); c2 = 2/dt; c4 = 4/dt^2; Keff0 = c2*C + spdiags(c4*M,0,n,n);
Y = zeros(numel(outidx),ns+1); Y(:,1) = a(outidx)+ag(1)*r(outidx); Npk = zeros(m.nb,1); nfail = 0;
for step = 1:ns
    un = u; vn = v; an = a; p = -M.*r*ag(step+1); ucur = u; conv = false;
    for it = 1:40
        acc = c4*(ucur-un-dt*vn)-an; vel = c2*(ucur-un)-vn;
        [f,K] = ogpi3_assemble(ucur,m,kb,kj,Fyv,cfg,st,false,nbw);
        R = M.*acc + C*vel + f - p; du = -((K+Keff0)\R); ucur = ucur+du;
        if norm(du) < 1e-13+1e-10*norm(ucur) && it > 1, conv = true; break; end
    end
    if ~conv, nfail = nfail+1; end
    acc = c4*(ucur-un-dt*vn)-an; vel = c2*(ucur-un)-vn;
    [~,~,st,Nb] = ogpi3_assemble(ucur,m,kb,kj,Fyv,cfg,st,true,nbw);
    u = ucur; v = vel; a = acc; Npk = max(Npk,abs(Nb));
    Y(:,step+1) = a(outidx)+ag(step+1)*r(outidx);
end
info.Npk = Npk; info.nfail = nfail; info.freqs = freqs; info.Fy = Fy;
end
