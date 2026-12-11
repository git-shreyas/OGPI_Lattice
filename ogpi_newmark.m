function [Y,E,Npk,sN,nfail] = ogpi_newmark(m,cfg,kb,kj,Fy,nbw,C,bd,bk,ag,dt,outidx,want_energy,s0)
%OGPI_NEWMARK  Newmark average-acceleration integration with Newton iterations (relative frame).
%   State vector s = [u; v; dj; z; dl] (length 2*ndof + 3*nb).
n = m.ndof; nbar = m.nb; ns = numel(ag)-1; M = m.M; r = m.r;
u = s0(1:n); v = s0(n+1:2*n);
st.dj = s0(2*n+1:2*n+nbar); st.z = s0(2*n+nbar+1:2*n+2*nbar); st.dl = s0(2*n+2*nbar+1:2*n+3*nbar);
[f0,~,~,~] = ogpi_assemble(u,m,kb,kj,Fy,cfg,st,false,nbw);
if ~isempty(bd), f0(bd) = f0(bd) + bk.*u(bd); end
a = (-M.*r*ag(1) - C*v - f0)./M;
Y = zeros(numel(outidx),ns+1); E = zeros(6,ns+1); Npk = zeros(nbar,1);
nfail = 0;
Y(:,1) = a(outidx) + ag(1)*r(outidx);
Ein = 0; Ed = 0; Eh = 0;
c2 = 2.0/dt; c4 = 4.0/dt^2;
Cs = c2*C; Md = diag(c4*M);
for step = 1:ns
    un = u; vn = v; an = a;
    p = -M.*r*ag(step+1);
    ucur = u; conv = false;
    for it = 1:40
        acc = c4*(ucur-un-dt*vn) - an;
        vel = c2*(ucur-un) - vn;
        [f,K,~,~] = ogpi_assemble(ucur,m,kb,kj,Fy,cfg,st,false,nbw);
        if ~isempty(bd)
            f(bd) = f(bd) + bk.*ucur(bd);
            for q = 1:numel(bd), K(bd(q),bd(q)) = K(bd(q),bd(q)) + bk(q); end
        end
        R = M.*acc + C*vel + f - p;
        du = -((K + Cs + Md)\R);
        ucur = ucur + du;
        if norm(du) < 1e-13 + 1e-10*norm(ucur) && it > 1
            conv = true; break;
        end
    end
    if ~conv, nfail = nfail + 1; end
    acc = c4*(ucur-un-dt*vn) - an;
    vel = c2*(ucur-un) - vn;
    stold = st;
    [~,~,st,Nb] = ogpi_assemble(ucur,m,kb,kj,Fy,cfg,st,true,nbw);
    if want_energy
        Ein = Ein - 0.5*(sum(vn.*M.*r)*ag(step) + sum(vel.*M.*r)*ag(step+1))*dt;
        Ed  = Ed + 0.5*(vn'*(C*vn) + vel'*(C*vel))*dt;
        jj = m.isj; dy = Fy./kj(jj);
        zbar = 0.5*(stold.z(jj)+st.z(jj));
        dh = (1.0-cfg.alpha)*Fy*zbar.*(st.dj(jj)-stold.dj(jj));
        dstore = 0.5*(1.0-cfg.alpha)*Fy*dy.*(st.z(jj).^2 - stold.z(jj).^2);
        Eh = Eh + sum(dh-dstore);
    end
    u = ucur; v = vel; a = acc;
    Npk = max(Npk, abs(Nb));
    Y(:,step+1) = a(outidx) + ag(step+1)*r(outidx);
    if want_energy
        KE = 0.5*sum(v.*M.*v);
        uf = [0; u]; ux = uf(m.idx);
        vx = m.Xj(:,1)+ux(:,3)-m.Xi(:,1)-ux(:,1); vy = m.Xj(:,2)+ux(:,4)-m.Xi(:,2)-ux(:,2);
        dlen = sqrt(vx.^2+vy.^2) - m.L0;
        Es = 0; jj = m.isj;
        dm = dlen(jj) - st.dj(jj);
        Es = Es + sum(0.5*kb(jj).*dm.^2 + 0.5*cfg.alpha*kj(jj).*st.dj(jj).^2 + 0.5*(1-cfg.alpha)*Fy*(Fy./kj(jj)).*st.z(jj).^2);
        Es = Es + sum(0.5*kb(~jj).*dlen(~jj).^2);
        if ~isempty(bd), Es = Es + sum(0.5*bk.*u(bd).^2); end
        E(:,step+1) = [KE; Es; Ein; Ed; Eh; KE+Es+Ed+Eh-Ein];
    end
end
sN = [u; v; st.dj; st.z; st.dl];
end
