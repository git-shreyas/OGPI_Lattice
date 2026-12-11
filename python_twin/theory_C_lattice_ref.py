"""Python reference for the MATLAB cross-check of Proposition 4 (lattice, layout S5, Bouc-Wen n=2, rho=2)."""
import numpy as np, json
import og_exp_nn as ex, og_het as H
from og_nn import THETA_NOM, measure
M = ex._M; LAY = [0, 4, 8, 10, 6]; J = np.where(M['isj'] == 1)[0]; h = 1e-3; A = ex.amplitude(2.0); LAW = np.array([2.0])
def out(th, fy=None):
    Y, *_ = H.simulate(M, th, ex.CFG['dt_fit'], ex.CFG['T'], A, list(range(M['ndof'])), nbw=LAW, fyfac=fy)
    return measure(Y, int(round(1/ex.CFG['fs']/ex.CFG['dt_fit'])), ex.CFG['fs'])[LAY].T.ravel()   # column-major like MATLAB
S = []
for e in J:
    fp = np.ones(M['nb']); fm = np.ones(M['nb']); fp[e] = np.exp(h); fm[e] = np.exp(-h); S.append((out(THETA_NOM, fp)-out(THETA_NOM, fm))/(2*h))
S = np.array(S).T; d = np.zeros(5); d[3] = h; sF = (out(THETA_NOM+d)-out(THETA_NOM-d))/(2*h); w = S.T@sF/(sF@sF)
res = dict(sumrule=float(np.linalg.norm(S.sum(1)-sF)/np.linalg.norm(sF)), wsum=float(w.sum()), w=w.tolist())
json.dump(res, open('results_theory/theoryC_lattice_ref.json', 'w'))
print('sum-rule %.3e  sum(w) %.6f\nweights %s' % (res['sumrule'], res['wsum'], ' '.join('%.4f' % x for x in w)))
