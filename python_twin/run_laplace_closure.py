"""B3: Laplace (Gauss-Newton) credible bands on the learned closure h_w(z, s), lattice, layout S5, 3% noise.
For each converged closure fit of the main study (results_o4_main.json, restarts from results_review/o4_lattice_restart.json):
  H = J^T J of the training residual (data scaled by sigma, plus the ridge rows sqrt(gamma) w), J by central differences in the
  26 unknowns (ln F_y, w); Sigma = H^{-1}; sd of h(z, s) = sqrt(g^T Sigma_ww g), g = dh/dw. 95% band = +-1.96 sd.
Also: visited range of z of the most loaded joint on the true trajectory, coverage of the true Bouc-Wen law by the band
inside and outside that range, and the Laplace sd of ln F_y against its actual error.
Run from python_twin/:  python run_laplace_closure.py  -> results_review/laplace_closure.json"""
import os, json, time, numpy as np, multiprocessing as mp
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import og_exp_nn as ex
from og_nn import THETA_NOM, hlaw, simulate, params_from_theta, joint_local, ALPHA
S5 = [0, 4, 8, 10, 6]; NW = 25; RIDGE = 1e-2; ZG = np.linspace(-0.98, 0.98, 99)
M_ = ex._M

def sim(args):
    p, A = args; th = THETA_NOM.copy(); th[3] = p[0]
    return ex.model_output(th, A, S5, nbw=np.r_[0.0, p[1:]])

def hcurve(w, s): return np.array([hlaw(float(s), z, 1.0, np.r_[0.0, w])[0] for z in ZG])
def htrue(s): return np.array([hlaw(float(s), z, 1.0, np.array([2.0]))[0] for z in ZG])

def visited_z(rho):
    """z history of the most loaded joint on the true trajectory (Bouc-Wen, identification time step)."""
    DT = ex.CFG['dt_fit']; T = ex.CFG['T']; A = ex.amplitude(rho); ns = int(round(T/DT)); ALL = np.arange(M_['ndof'])
    Y, _, _, _, ag = simulate(M_, THETA_NOM, DT, T, A, ALL, nbw=np.array([2.0])); Npk = simulate.last['Npk']
    a = Y-ag[None, :]*M_['r'][:, None]; v = np.zeros_like(a); u = np.zeros_like(a)
    for n in range(ns):
        v[:, n+1] = v[:, n]+0.5*DT*(a[:, n]+a[:, n+1]); u[:, n+1] = u[:, n]+DT*v[:, n]+0.25*DT**2*(a[:, n]+a[:, n+1])
    isj = np.where(M_['isj'] == 1)[0]; e = isj[np.argmax(Npk[isj])]
    def elong(uu):
        i, j = M_['conn'][e]
        ui = [uu[M_['dofmap'][i, c]] if M_['dofmap'][i, c] >= 0 else 0.0 for c in (0, 1)]
        uj = [uu[M_['dofmap'][j, c]] if M_['dofmap'][j, c] >= 0 else 0.0 for c in (0, 1)]
        return np.hypot(M_['X'][j, 0]+uj[0]-M_['X'][i, 0]-ui[0], M_['X'][j, 1]+uj[1]-M_['X'][i, 1]-ui[1])-M_['L0'][e]
    el = np.array([elong(u[:, k]) for k in range(ns+1)])
    kb, kj, Fy, xi = params_from_theta(M_, THETA_NOM); dj = 0.0; z = 0.0; dprev = 0.0; zs = []; ss = []
    for d in el:
        _, _, djn, zn = joint_local(d, dprev, dj, z, kb[e], kj[e], Fy, ALPHA, np.array([2.0]))
        ss.append(np.sign(djn-dj)); zs.append(zn); dj, z, dprev = djn, zn, d
    zs = np.array(zs); ss = np.array(ss)
    lo = {+1: float(zs[ss > 0].min()), -1: float(zs[ss < 0].min())}; hi = {+1: float(zs[ss > 0].max()), -1: float(zs[ss < 0].max())}
    return dict(lo=lo, hi=hi)

if __name__ == '__main__':
    t0 = time.time()
    O = [x for x in json.load(open('results_o4_main.json')) if x['method'] == 'nn']
    RS = {(x['rho'], x['seed']): x for x in json.load(open('results_review/o4_lattice_restart.json'))}
    out = []; VIS = {}
    with mp.Pool(10) as pool:
        for rho in (0.5, 2.0, 5.0):
            VIS[rho] = visited_z(rho)
            A = ex.amplitude(rho); Yc = ex.truth_data(THETA_NOM, A); sig = ex.noise_sigma(Yc); sg = sig[S5][:, None]
            for rec in [RS.get((x['rho'], x['seed']), x) for x in O if x['rho'] == rho]:
                p = np.r_[THETA_NOM[3]+rec['lnFy_err'], rec['w']]; h = 1e-3; n = len(p)
                tasks = [(p+h*np.eye(n)[k], A) for k in range(n)]+[(p-h*np.eye(n)[k], A) for k in range(n)]
                Ys = pool.map(sim, tasks)
                J = np.array([((Ys[k]-Ys[n+k])/(2*h)/sg).ravel() for k in range(n)]).T
                H = J.T@J; H[1:, 1:] += RIDGE*np.eye(NW)
                S = np.linalg.inv(H)
                band = {}
                for s in (+1, -1):
                    hw = hcurve(rec['w'], s); g = []
                    for k in range(NW):
                        dw = np.zeros(NW); dw[k] = 1e-5
                        g.append((hcurve(np.array(rec['w'])+dw, s)-hcurve(np.array(rec['w'])-dw, s))/2e-5)
                    g = np.array(g)                                  # NW x nz
                    sd = np.sqrt(np.einsum('kz,kl,lz->z', g, S[1:, 1:], g))
                    ht = htrue(s); inside = (ZG >= VIS[rho]['lo'][s]) & (ZG <= VIS[rho]['hi'][s])
                    cov = np.abs(hw-ht) <= 1.96*sd
                    band[str(s)] = dict(h=hw.tolist(), sd=sd.tolist(), htrue=ht.tolist(), inside=inside.tolist(),
                                        cover_in=float(cov[inside].mean()) if inside.any() else None,
                                        cover_out=float(cov[~inside].mean()) if (~inside).any() else None,
                                        sd_in_med=float(np.median(sd[inside])) if inside.any() else None,
                                        sd_out_med=float(np.median(sd[~inside])) if (~inside).any() else None)
                r = dict(rho=rho, seed=rec['seed'], cost_floor_ratio=rec['cost']/rec['cost_floor'], lnFy_err=rec['lnFy_err'],
                         sd_lnFy=float(np.sqrt(S[0, 0])), band=band)
                out.append(r)
                print('rho=%g seed=%d cost/floor %.2f  lnFy err %+.2e  Laplace sd %.2e | load: cover in %.2f out %s, sd in %.3f out %s | unload: cover in %.2f, sd in %.3f'
                      % (rho, rec['seed'], r['cost_floor_ratio'], r['lnFy_err'], r['sd_lnFy'], band['1']['cover_in'], band['1']['cover_out'],
                         band['1']['sd_in_med'], band['1']['sd_out_med'], band['-1']['cover_in'], band['-1']['sd_in_med']), flush=True)
    json.dump(dict(z=ZG.tolist(), visited=VIS, runs=out), open('results_review/laplace_closure.json', 'w'))
    print('ALLDONE %.1f min' % ((time.time()-t0)/60), flush=True)
