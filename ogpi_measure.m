function Yo = ogpi_measure(Y,step,cfg)
%OGPI_MEASURE  Decimate to the sensor rate and apply the zero-phase FIR low-pass (identical for truth and model).
ntap = 101; fs = cfg.fs; fc = cfg.fc;
n = (-(ntap-1)/2:(ntap-1)/2)';
x = 2*fc/fs*n;
sn = ones(size(x)); nz = (x ~= 0); sn(nz) = sin(pi*x(nz))./(pi*x(nz));
h = 2*fc/fs*sn.*(0.5+0.5*cos(2*pi*n/ntap));
h = h/sum(h);
Yd = Y(:,1:step:end);
p = (ntap-1)/2; nt = size(Yd,2);
Yo = zeros(size(Yd));
for i = 1:size(Yd,1)
    xi = Yd(i,:)';
    xp = [xi(p+1:-1:2); xi; xi(end-1:-1:end-p)];
    cf = conv(xp,h);                              % 'full'
    Yo(i,:) = cf(ntap:ntap+nt-1)';
end
end
