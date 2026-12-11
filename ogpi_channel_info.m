function [F,sig,y0] = ogpi_channel_info(m,cfg,theta,A,varargin)
%OGPI_CHANNEL_INFO  Per-channel Fisher information matrices F_i (5x5) at theta; common noise floor.
opt = struct('off',0,'boundary',[],'nbw',cfg.nbw,'level',cfg.noise);
for i = 1:2:numel(varargin), opt.(varargin{i}) = varargin{i+1}; end
out = (1:m.ndof)';
f = @(th) ogpi_model_output(m,cfg,th,A,out,'off',opt.off,'boundary',opt.boundary,'nbw',opt.nbw);
y0 = f(theta);
sig = ogpi_noise_sigma(y0,opt.level);
J = ogpi_jac_fd(f,theta,1:5);
nt = size(y0,2);
F = zeros(m.ndof,5,5);
for i = 1:m.ndof
    % rows of the flattened output belonging to channel i (column-major flattening: index i + (k-1)*ndof)
    Ji = J(i:m.ndof:end,:)/sig(i);
    F(i,:,:) = Ji'*Ji;
end
end
