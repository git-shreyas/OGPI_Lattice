function [N,dN,dj,z] = ogpi_joint_step(delta,djn,zn,kb,kj,Fy,alpha,nbw,eps_s)
%OGPI_JOINT_STEP  One implicit step of the series bar + friction-type joint (vectorised).
%   nbw > 0: Bouc-Wen exponent n;  nbw < 0: Dahl law with exponent i = -nbw.
%   Unknowns (dj,z) solve  R1 = kb(delta-dj) - alpha*kj*dj - (1-alpha)*Fy*z = 0,
%                          R2 = z - zn - q*h(z,q) = 0,   q = (dj-djn)/dy.
dy = Fy./kj;
dj = djn; z = zn;
active = true(size(delta));
for it = 1:60
    [R1,R2,J11,J12,J21,J22] = local_res(delta,djn,zn,dj,z,kb,kj,Fy,alpha,nbw,eps_s,dy);
    det = J11.*J22 - J12.*J21;
    ddj = -(J22.*R1 - J12.*R2)./det;
    dz  = -(-J21.*R1 + J11.*R2)./det;
    dj(active) = dj(active) + ddj(active);
    z(active)  = z(active)  + dz(active);
    conv = (abs(ddj) < 1e-13*dy + 1e-12*abs(dj)) & (abs(dz) < 1e-12);
    active = active & ~conv;
    if ~any(active), break; end
end
[~,~,J11,J12,J21,J22] = local_res(delta,djn,zn,dj,z,kb,kj,Fy,alpha,nbw,eps_s,dy);
det = J11.*J22 - J12.*J21;
ddjdd = -(J22.*kb)./det;
N  = kb.*(delta-dj);
dN = kb.*(1.0-ddjdd);
end

function [R1,R2,J11,J12,J21,J22] = local_res(delta,djn,zn,dj,z,kb,kj,Fy,alpha,nbw,eps_s,dy)
q  = (dj-djn)./dy;
if nbw > 0                                   % Bouc-Wen friction type (beta = gamma = 1/2), exponent n = nbw
    w  = q.*z;
    sq = sqrt(w.*w + eps_s*eps_s);
    s  = w./sq;
    ds = eps_s*eps_s./(sq.*sq.*sq);
    az = abs(z);
    pz = az.^nbw;
    h  = 1.0 - pz.*(0.5*s+0.5);
    dpz = nbw*az.^(nbw-1.0).*sign(z);
    dh_dz = -dpz.*(0.5*s+0.5) - pz.*0.5.*ds.*q;
    dh_dd = -pz.*0.5.*ds.*z./dy;
else                                          % Dahl law: dz = q (1 - z sgn q)^i, i = -nbw (smoothed sign)
    ii = -nbw;
    sq = sqrt(q.*q + eps_s*eps_s);
    s  = q./sq;
    ds = eps_s*eps_s./(sq.*sq.*sq);
    base = max(1.0 - z.*s, 0.0);
    if ii == 1, bp = ones(size(z)); else, bp = base.^(ii-1.0); end
    h  = base.*bp;
    dh_dz = -ii*s.*bp;
    dh_dd = -ii*z.*ds.*bp./dy;
end
R1 = kb.*(delta-dj) - alpha*kj.*dj - (1.0-alpha)*Fy.*z;
R2 = z - zn - q.*h;
J11 = -kb - alpha*kj;
J12 = -(1.0-alpha)*Fy.*ones(size(z));
J21 = -h./dy - q.*dh_dd;
J22 = 1.0 - q.*dh_dz;
end
