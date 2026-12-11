function tf = ogpi_has_parallel()
%OGPI_HAS_PARALLEL  True if MATLAB's Parallel Computing Toolbox is available and licensed (never true in Octave).
tf = false;
if exist('OCTAVE_VERSION','builtin') ~= 0, return; end
try
    tf = license('test','Distrib_Computing_Toolbox') && ~isempty(ver('parallel'));
catch
    tf = false;
end
end
