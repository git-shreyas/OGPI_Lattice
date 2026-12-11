function [f,K,st,Nb] = ogpi3_assemble(u,m,kb,kj,Fyv,cfg,st,commit,nbw)
%OGPI3_ASSEMBLE  3D space-truss restoring force f = B(u)'N and consistent tangent (sparse) from the local operators.
%   Fyv: slip load per member (nb x 1). Uses ogpi_joint_local (vectorised; per-joint slip loads allowed).
uf = [0; u(:)]; ux = uf(m.idx);
v = m.Xj - m.Xi + ux(:,4:6) - ux(:,1:3);
l = sqrt(sum(v.^2,2)); delta = l - m.L0; nv = v./l;
N = kb.*delta; dN = kb; jj = m.isj;
[Nj,dNj,dje,ze] = ogpi_joint_local(delta(jj),st.dl(jj),st.dj(jj),st.z(jj),kb(jj),kj(jj),Fyv(jj),cfg.alpha,nbw,cfg.eps_s,cfg.sub_frac);
N(jj) = Nj; dN(jj) = dNj; Nb = N;
g = [-nv, nv]; fc = N.*g;
f = accumarray(m.idx(:), fc(:), [m.ndof+1,1]); f = f(2:end);
nb = m.nb; rows = zeros(36*nb,1); cols = rows; vals = rows; c = 0; Nl = N./l;
for a = 1:6
    for b = 1:6
        ia = mod(a-1,3)+1; ib = mod(b-1,3)+1;
        P = double(ia==ib) - nv(:,ia).*nv(:,ib);
        sg = 1; if (a<=3) ~= (b<=3), sg = -1; end
        rows(c+1:c+nb) = m.idx(:,a); cols(c+1:c+nb) = m.idx(:,b); vals(c+1:c+nb) = dN.*g(:,a).*g(:,b) + sg*Nl.*P; c = c+nb;
    end
end
K = sparse(rows,cols,vals,m.ndof+1,m.ndof+1); K = K(2:end,2:end);
if commit, st.dj(jj) = dje; st.z(jj) = ze; st.dl(jj) = delta(jj); end
end
