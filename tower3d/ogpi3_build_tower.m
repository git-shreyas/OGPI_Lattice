function m = ogpi3_build_tower()
%OGPI3_BUILD_TOWER  30 m square-based self-supporting lattice transmission tower (space truss, 108 DOF).
%   Legs, plan bracing (21-30 m) and cross-arm members are elastic (kind 0); the horizontals and X-diagonals of the
%   four faces are bars in series with hysteretic slip joints (kind 1). Corners per level: A(-,-) B(+,-) C(+,+) D(-,+).
%   Face k (k = 1..4) is the side between corners k and k+1. Two cross-arm levels carry conductor (24 m) and earth wire (30 m).
LV = [0 4 8 12 16.5 21 24 27 30]; nl = numel(LV); E = 210e9; rho_s = 7850; cf = 1.35;
hw = @(z) 3.0-(3.0-0.9)*min(z,21.0)/21.0;
X = zeros(4*nl+4,3);
for l = 1:nl, b = hw(LV(l)); X(4*(l-1)+(1:4),:) = [-b -b LV(l); b -b LV(l); b b LV(l); -b b LV(l)]; end
c = @(l,k) 4*(l-1)+k;                                     % node number (l = 1..nl, k = 1..4)
tip = [-4.5 24 7 6; 4.5 24 7 6; -3.5 30 9 8; 3.5 30 9 8];  % x, z, top level, bottom level
tmass = [1200 1200 800 800]; tid = zeros(4,1);
for t = 1:4, tid(t) = 4*nl+t; X(tid(t),:) = [tip(t,1) 0 tip(t,2)]; end
conn = zeros(0,2); kind = zeros(0,1); area = zeros(0,1); face = zeros(0,1);
    function add(i,j,k,a,f), conn(end+1,:) = [i j]; kind(end+1,1) = k; area(end+1,1) = a; face(end+1,1) = f; end
for l = 1:nl-1, a = 30e-4; if LV(l) >= 21, a = 18e-4; end, for k = 1:4, add(c(l,k),c(l+1,k),0,a,0); end, end
for l = 2:nl, a = 6e-4; if LV(l) >= 21, a = 4e-4; end, for k = 1:4, add(c(l,k),c(l,mod(k,4)+1),1,a,k); end, end
for l = 1:nl-1
    a = 8e-4; if LV(l) >= 12, a = 6e-4; end, if LV(l) >= 21, a = 4e-4; end
    for k = 1:4, k2 = mod(k,4)+1; add(c(l,k),c(l+1,k2),1,a,k); add(c(l,k2),c(l+1,k),1,a,k); end
end
for l = 6:9, add(c(l,1),c(l,3),0,6e-4,0); add(c(l,2),c(l,4),0,6e-4,0); end
for t = 1:4
    if tip(t,1) < 0, ks = [1 4]; else, ks = [2 3]; end
    for k = ks, add(c(tip(t,3),k),tid(t),0,12e-4,0); add(c(tip(t,4),k),tid(t),0,10e-4,0); end
end
nn = size(X,1); nb = size(conn,1);
dofmap = zeros(nn,3); d = 0;
for n = 5:nn, dofmap(n,:) = d+(1:3); d = d+3; end
Xi = X(conn(:,1),:); Xj = X(conn(:,2),:); L0 = sqrt(sum((Xj-Xi).^2,2)); kb0 = E*area./L0;
mn = zeros(nn,1);
for e = 1:nb, me = cf*rho_s*area(e)*L0(e); mn(conn(e,1)) = mn(conn(e,1))+0.5*me; mn(conn(e,2)) = mn(conn(e,2))+0.5*me; end
steel = sum(mn); mn(tid) = mn(tid)+tmass(:);
M = zeros(d,1); for n = 5:nn, M(dofmap(n,:)) = mn(n); end
idx = ones(nb,6);                                          % global dof + 1 (1 = fixed), for uf = [0; u]
for e = 1:nb, for s = 1:2, nd = conn(e,s); for q = 1:3, if dofmap(nd,q) > 0, idx(e,3*(s-1)+q) = dofmap(nd,q)+1; end, end, end, end
m = struct('X',X,'conn',conn,'kind',kind,'face',face,'dofmap',dofmap,'ndof',d,'nb',nb,'Xi',Xi,'Xj',Xj,'L0',L0,'kb0',kb0, ...
           'isj',kind==1,'M',M,'idx',idx,'tips',tid,'steel_mass',steel,'LV',LV);
end
