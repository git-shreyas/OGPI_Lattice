function ag = ogpi_excitation(t,A,off,fmin,fmax,K,tramp)
%OGPI_EXCITATION  Deterministic multi-sine ground acceleration (no RNG), rms-normalised then scaled by A.
if nargin < 3 || isempty(off),  off = 0.0; end
if nargin < 4 || isempty(fmin), fmin = 0.5; end
if nargin < 5 || isempty(fmax), fmax = 12.0; end
if nargin < 6 || isempty(K),    K = 60; end
if nargin < 7 || isempty(tramp),tramp = 0.5; end
t = t(:)';
k = 1:K;
f = fmin + (fmax-fmin)*(k-0.5)/K;
ph = 2*pi*mod(k*0.6180339887498949 + off, 1.0);
T = t(end);
env = ones(size(t));
m1 = t < tramp; m2 = t > T-tramp;
env(m1) = sin(0.5*pi*t(m1)/tramp).^2;
env(m2) = sin(0.5*pi*(T-t(m2))/tramp).^2;
s = zeros(size(t));
for kk = 1:K
    s = s + cos(2*pi*f(kk)*t + ph(kk));
end
s = s.*env;
s = s/sqrt(K/2.0);
ag = A*s;
ag = ag(:);
end
