function [C,freqs] = ogpi_rayleigh(K0,M,xi)
%OGPI_RAYLEIGH  Rayleigh damping with ratio xi at the first two modes of (K0,M).
Mi = 1./sqrt(M);
A = (Mi*ones(1,numel(M))).*K0.*(ones(numel(M),1)*Mi');
A = 0.5*(A+A');
w2 = sort(eig(A));
w = sqrt(max(w2,1e-12));
a0 = 2*xi*w(1)*w(2)/(w(1)+w(2));  a1 = 2*xi/(w(1)+w(2));
C = a0*diag(M) + a1*K0;
freqs = w/(2*pi);
end
