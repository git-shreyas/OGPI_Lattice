function res = ogpi_run_E4()
%OGPI_RUN_E4  Sensor placement: greedy D-optimal selection versus exhaustive search (uses results/E1.mat, n = 2).
%   D-criterion  f(S) = log det(F0 + sum_{i in S} F_i) - log det(F0),  F0 = 1e-2*I.  f is monotone submodular, so greedy
%   attains at least (1-1/e) of the optimum; here it is compared with the exact optimum.
S = load('results/E1.mat'); out = S.out;
a = find(out.nbws == 2); rhos = out.rhos; F0 = 1e-2*eye(5); nd = size(out.F,3);
names = {'n3x','n3y','n4x','n4y','n5x','n5y','n6x','n6y','n7x','n7y','n8x','n8y'};   % free nodes 3..8 (1-based)
fobj = @(Fi,Ssel) logdet(F0+reshape(sum(Fi(Ssel,:,:),1),5,5)) - logdet(F0);
res = struct('rho',{},'k',{},'ratio',{},'greedy',{},'opt',{},'sd_greedy',{},'sd_opt',{},'sd_random_median',{});
for rho = [0.5 0.75 1.0 2.0 4.0]
    b = find(abs(rhos-rho)<1e-9); if isempty(b), continue; end; Fi = squeeze(out.F(a,b,:,:,:));   % nd x 5 x 5
    for k = [3 4 5]
        C = nchoosek(1:nd,k); vals = zeros(size(C,1),1); sdF = zeros(size(C,1),1);
        for i = 1:size(C,1)
            vals(i) = fobj(Fi,C(i,:)); sd = ogpi_crlb(squeeze(sum(Fi(C(i,:),:,:),1))); sdF(i) = sd(4);
        end
        [vo,io] = max(vals);
        Sg = []; for t = 1:k, best = -inf;
            for c = setdiff(1:nd,Sg), v = fobj(Fi,[Sg c]); if v > best, best = v; bc = c; end, end
            Sg(end+1) = bc; end %#ok<AGROW>
        sdg = ogpi_crlb(squeeze(sum(Fi(Sg,:,:),1)));
        res(end+1) = struct('rho',rho,'k',k,'ratio',fobj(Fi,Sg)/vo,'greedy',Sg,'opt',C(io,:),'sd_greedy',sdg(4),'sd_opt',sdF(io),'sd_random_median',median(sdF)); %#ok<AGROW>
        fprintf('rho=%.2f k=%d: greedy/opt=%.4f  std(lnFy): greedy %.2e, D-opt %.2e, best possible %.2e, median over all layouts %.2e\n',rho,k,fobj(Fi,Sg)/vo,sdg(4),sdF(io),min(sdF),median(sdF));
    end
end
save('-v7','results/E4.mat','res','names');
end

function v = logdet(A)
A = squeeze(A); A = 0.5*(A+A'); v = 2*sum(log(diag(chol(A))));
end
