function Y = ogpi_truth_data(m,cfg,theta,A,varargin)
%OGPI_TRUTH_DATA  "Measured" data: all 12 DOFs, generated with the finer time step dt_true (no inverse crime).
Y = ogpi_model_output(m,cfg,theta,A,(1:m.ndof)',varargin{:},'dt',cfg.dt_true);
end
