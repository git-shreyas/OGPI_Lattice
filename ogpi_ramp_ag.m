function ag = ogpi_ramp_ag(t,A_low,A_high,t1,t2,off)
%OGPI_RAMP_AG  Excitation whose amplitude steps smoothly from A_low (stick regime) to A_high (slip regime).
if nargin < 4, t1 = 1.8; end
if nargin < 5, t2 = 2.2; end
if nargin < 6, off = 0; end
t = t(:);
w = min(max((t-t1)/(t2-t1),0),1); w = 0.5-0.5*cos(pi*w);
ag = ogpi_excitation(t,1.0,off).*(A_low+(A_high-A_low)*w);
end
