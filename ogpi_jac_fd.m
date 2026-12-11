function J = ogpi_jac_fd(f,theta,idx,h)
%OGPI_JAC_FD  Central finite-difference Jacobian of f(theta) with respect to theta(idx) (outputs flattened).
if nargin < 4, h = 1e-3; end
J = [];
for k = idx(:)'
    d = zeros(size(theta)); d(k) = h;
    yp = f(theta+d); ym = f(theta-d);
    J(:,end+1) = (yp(:)-ym(:))/(2*h); %#ok<AGROW>
end
end
