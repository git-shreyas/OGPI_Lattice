function m = ogpi_build_model()
%OGPI_BUILD_MODEL  Planar steel truss (3 panels, 14 bars, 12 free DOFs, 8 slip-prone bracing bars).
W = 2.0; H = 1.5;
X = zeros(8,2);
for l = 0:3
    X(2*l+1,:) = [0, l*H];  X(2*l+2,:) = [W, l*H];
end
conn = zeros(0,2); kind = zeros(0,1);
for l = 0:2                                   % chords
    conn(end+1,:) = [2*l, 2*l+2]; kind(end+1,1) = 0;
    conn(end+1,:) = [2*l+1, 2*l+3]; kind(end+1,1) = 0;
end
for l = 1:3                                   % horizontals
    conn(end+1,:) = [2*l, 2*l+1]; kind(end+1,1) = 1;
end
dg = [0 3; 1 2; 3 4; 2 5; 4 7];               % diagonals incl. two counter-diagonals
conn = [conn; dg]; kind = [kind; ones(5,1)];
conn = conn + 1;                              % 1-based node numbers
nb = size(conn,1);
dofmap = zeros(8,2);                          % 0 = fixed
d = 0;
for n = 3:8
    dofmap(n,:) = [d+1, d+2]; d = d+2;
end
ndof = d;
E = 210e9;
A = 6e-4*ones(nb,1); A(kind==0) = 12e-4;
Xi = X(conn(:,1),:); Xj = X(conn(:,2),:);
L0 = sqrt(sum((Xj-Xi).^2,2));
kb0 = E*A./L0;
Mv = zeros(ndof,1);
mlev = [1500 1500 3000];                      % lumped mass per node at levels 1..3 [kg]
for n = 3:8
    lev = floor((n-1)/2);                     % 0-based node (n-1) -> level floor((n-1)/2)
    Mv(dofmap(n,:)) = mlev(lev);
end
r = zeros(ndof,1); r(1:2:end) = 1;
% index map into [0; u]: fixed DOFs point to the zero slot (index 1)
idx = ones(nb,4);
for e = 1:nb
    for k = 1:2
        for c = 1:2
            dn = dofmap(conn(e,k),c);
            if dn > 0, idx(e,2*(k-1)+c) = dn+1; end
        end
    end
end
m.X = X; m.conn = conn; m.kind = kind; m.dofmap = dofmap; m.ndof = ndof; m.nb = nb;
m.Xi = Xi; m.Xj = Xj; m.L0 = L0; m.kb0 = kb0; m.isj = (kind==1); m.M = Mv; m.r = r; m.idx = idx;
end
