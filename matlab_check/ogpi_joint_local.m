function [N,dN,dj,z] = ogpi_joint_local(delta,dl,djn,zn,kb,kj,Fy,alpha,nbw,eps_s,sub_frac)
%OGPI_JOINT_LOCAL  Sub-stepped local operator (vectorised over joint bars, per-bar sub-step counts).
%   Fy is a scalar (common slip load) or a vector with one slip load per joint bar.
dy = Fy./kj;
nsub = max(1, ceil(abs(delta-dl)./(sub_frac*dy)));
nsub = min(nsub,600);
dj = djn; z = zn; N = zeros(size(delta)); dN = kb;
for k = 1:max(nsub)
    act = (nsub >= k);
    dk = dl(act) + (delta(act)-dl(act)).*k./nsub(act);
    if isscalar(Fy), Fa = Fy; else, Fa = Fy(act); end
    [Nk,dNk,djk,zk] = ogpi_joint_step(dk,dj(act),z(act),kb(act),kj(act),Fa,alpha,nbw,eps_s);
    N(act) = Nk; dN(act) = dNk; dj(act) = djk; z(act) = zk;
end
end
