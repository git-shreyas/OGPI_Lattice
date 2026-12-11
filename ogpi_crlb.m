function [sd,ev] = ogpi_crlb(Fsum)
%OGPI_CRLB  Cramer-Rao standard deviations (log-parameters) and FIM eigenvalues.
Fsum = 0.5*(Fsum+Fsum');
ev = sort(eig(Fsum));
if ev(1) <= 0, Cc = pinv(Fsum); else, Cc = inv(Fsum); end
sd = sqrt(max(diag(Cc),0))';
end
