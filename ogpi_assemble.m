function [f,K,st,Nb] = ogpi_assemble(u,m,kb,kj,Fy,cfg,st,commit,nbw)
%OGPI_ASSEMBLE  Global restoring force f = B(u)'*N and consistent tangent K_T from the local operators.
%   st: struct with committed joint states dj, z and committed bar elongation dl (all nb x 1).
%   If commit is true the returned st holds the trial states (otherwise st is returned unchanged).
if nargin < 9, nbw = cfg.nbw; end
ndof = m.ndof;
uf = [0; u(:)];
ux = uf(m.idx);                                   % nb x 4 element displacements
vx = m.Xj(:,1) + ux(:,3) - m.Xi(:,1) - ux(:,1);
vy = m.Xj(:,2) + ux(:,4) - m.Xi(:,2) - ux(:,2);
l  = sqrt(vx.^2 + vy.^2);
delta = l - m.L0;
nx = vx./l; ny = vy./l;
N  = kb.*delta;  dN = kb;
jj = m.isj;
if any(jj)
    [Nj,dNj,dje,ze] = ogpi_joint_local(delta(jj),st.dl(jj),st.dj(jj),st.z(jj),kb(jj),kj(jj),Fy,cfg.alpha,nbw,cfg.eps_s,cfg.sub_frac);
    N(jj) = Nj; dN(jj) = dNj;
end
Nb = N;
g = [-nx, -ny, nx, ny];                           % nb x 4
fc = N.*g;
f = accumarray(m.idx(:), fc(:), [ndof+1, 1]);
f = f(2:end);
% element tangents: dN*g*g' + (N/l)*[P -P; -P P],  P = I - n*n'
P11 = 1-nx.^2; P12 = -nx.*ny; P22 = 1-ny.^2;
Pb = cell(2,2); Pb{1,1} = P11; Pb{1,2} = P12; Pb{2,1} = P12; Pb{2,2} = P22;
rows = zeros(size(m.idx,1)*16,1); cols = rows; vals = rows;
nbar = size(m.idx,1); c = 0;
for a = 1:4
    for b = 1:4
        v = dN.*g(:,a).*g(:,b);
        ia = mod(a-1,2)+1; ib = mod(b-1,2)+1;
        sg = 1; if (a<=2) ~= (b<=2), sg = -1; end
        v = v + sg*(N./l).*Pb{ia,ib};
        rows(c+1:c+nbar) = m.idx(:,a); cols(c+1:c+nbar) = m.idx(:,b); vals(c+1:c+nbar) = v;
        c = c + nbar;
    end
end
K = accumarray([rows cols], vals, [ndof+1, ndof+1]);
K = K(2:end,2:end);
if commit
    st.dj(jj) = dje; st.z(jj) = ze; st.dl(jj) = delta(jj);
end
end
