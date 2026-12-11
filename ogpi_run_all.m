function ogpi_run_all(mode)
%OGPI_RUN_ALL  Run the self-test and the five studies.   mode = 'full' (paper-scale) or 'quick' (smoke test).
%   Typical run time on a 10-core machine with the Parallel Computing Toolbox: 'full' about 1-2 hours, 'quick' minutes.
%   Without parallel workers (or in Octave) 'full' takes many hours: run E1-E5 separately or use 'quick'.
if nargin < 1, mode = 'quick'; end
fprintf('== OGPI self-test ==\n');
if ~ogpi_selftest(true), error('Self-test failed: do not trust the results.'); end
if strcmp(mode,'full')
    ogpi_run_E1();  ogpi_run_E4();
    ogpi_run_E2(30); ogpi_run_E3(); ogpi_run_E5(30); ogpi_run_E6();
else
    ogpi_run_E1([0.2 0.5 1.0 2.0],2); 
    ogpi_run_E2(2,[2.0]); ogpi_run_E3(1e3,2.0); ogpi_run_E5(2); ogpi_run_E6();
end
fprintf('Results saved in ./results. Run ogpi_make_figures to draw the figures.\n');
end
