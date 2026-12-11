import numpy as np, itertools, json
RHOS = np.array([0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0, 8.0]); LAWN = ['BW m=2', 'BW m=4', 'Dahl m=1']
def brackets():
    """Fisher brackets [rho_F(0.1), rho_F(0.01)] of the marginal CRLB of ln F_y (5 unknowns, baseline layouts)."""
    def rF(sd, tau):
        i = next((k for k, v in enumerate(sd) if v < tau), None); return float(np.sqrt(RHOS[i-1]*RHOS[i])) if i else None
    def crlb(F):
        return np.sqrt(np.diag(np.linalg.inv(F)))
    F1 = np.load('e1_F.npy'); LAY = [0, 4, 8, 10, 6]; D = json.load(open('o2_dahl.json')); T = json.load(open('tower_ident.json'))
    out = {}
    for j, lab in enumerate(LAWN):
        if j < 2: sd = [crlb(F1[j, b][LAY].sum(0))[3] for b in range(10)]
        else: sd = [s[3] for s in D['-1.0']['sd']]
        out[('lattice', lab)] = (rF(sd, 0.1), rF(sd, 0.01))
        tl = {'BW m=2': 'BW n=2', 'BW m=4': 'BW n=4', 'Dahl m=1': 'Dahl i=1'}[lab]
        sdt = [s[3] for s in T[tl]['sd']]; out[('tower', lab)] = (rF(sdt, 0.1), rF(sdt, 0.01))
    return out
def kmedoids(Dm, k=3):
    n = Dm.shape[0]; best = None
    for med in itertools.combinations(range(n), k):
        lab = np.argmin(Dm[:, med], axis=1); c = sum(Dm[i, med[lab[i]]] for i in range(n))
        if best is None or c < best[0]: best = (c, med, lab)
    return best[2]
def boundary_from_labels(lab):
    n = len(lab); first = min(i for i in range(n) if lab[i] == lab[-1])
    return float(np.sqrt(RHOS[first-1]*RHOS[first])) if first > 0 else float(RHOS[0])
def subspace_mac(Ds, r=2):
    U = [np.linalg.svd(D, full_matrices=False)[0][:, :r] for D in Ds]; n = len(U); M = np.zeros((n, n))
    for i in range(n):
        for j in range(n): M[i, j] = np.mean(np.linalg.svd(U[i].T@U[j], compute_uv=False)**2)
    return M
def trac(Ds):
    V = [D.ravel()/np.linalg.norm(D) for D in Ds]; n = len(V)
    return np.array([[(V[i]@V[j])**2 for j in range(n)] for i in range(n)])
def segfit(x, y, nseg=3, ngrid=200, minpts=2):
    """Continuous piecewise-linear least-squares fit of y(x) with nseg segments; knots by exhaustive grid search.
    Each segment must contain at least `minpts` data points. Returns knots, sse."""
    g = np.linspace(x[0], x[-1], ngrid)[1:-1]; best = (np.inf, None)
    for ks in itertools.combinations(g, nseg-1):
        cnt = np.histogram(x, bins=np.r_[x[0]-1e-9, ks, x[-1]+1e-9])[0]
        if (cnt < minpts).any(): continue
        X = np.c_[np.ones_like(x), x, *[np.maximum(x-k, 0) for k in ks]]
        c, *_ = np.linalg.lstsq(X, y, rcond=None); sse = np.sum((X@c-y)**2)
        if sse < best[0]: best = (sse, ks)
    return np.array(best[1]), best[0]
def amp_break(dev, nseg=3):
    k, _ = segfit(np.log(RHOS), np.log(dev), nseg); return float(np.exp(k[0])), np.exp(k)
def sd_curves():
    F1 = np.load('e1_F.npy'); LAY = [0, 4, 8, 10, 6]; D = json.load(open('o2_dahl.json')); T = json.load(open('tower_ident.json')); out = {}
    for j, lab in enumerate(LAWN):
        out[('lattice', lab)] = np.array([np.sqrt(np.linalg.inv(F1[j, b][LAY].sum(0))[3, 3]) for b in range(10)]) if j < 2 else np.array([s[3] for s in D['-1.0']['sd']])
        tl = {'BW m=2': 'BW n=2', 'BW m=4': 'BW n=4', 'Dahl m=1': 'Dahl i=1'}[lab]; out[('tower', lab)] = np.array([s[3] for s in T[tl]['sd']])
    return out
def rho_at(sd, tau):
    """Continuous activation ratio at which the marginal CRLB of ln F_y first falls to tau (log-log interpolation)."""
    ls, lr = np.log(sd), np.log(RHOS)
    for i in range(len(sd)-1):
        if sd[i] >= tau > sd[i+1]: return float(np.exp(lr[i]+(np.log(tau)-ls[i])*(lr[i+1]-lr[i])/(ls[i+1]-ls[i])))
    return None
def brackets_cont():
    return {k: (rho_at(v, 0.1), rho_at(v, 0.01)) for k, v in sd_curves().items()}
def psd(D, fs=200.0, nseg=256):
    from numpy.fft import rfft
    w = np.hanning(nseg); step = nseg//2; P = 0
    for c in range(D.shape[0]):
        x = D[c]
        for s in range(0, x.size-nseg+1, step):
            P = P+np.abs(rfft(w*(x[s:s+nseg]-x[s:s+nseg].mean())))**2
    return P
def frac(Ds, fmax_bin=None, log=False):
    P = [psd(D) for D in Ds]
    if fmax_bin: P = [p[:fmax_bin] for p in P]
    if log: P = [np.log(p+1e-30*p.max()) for p in P]; P = [p-p.mean() for p in P]
    V = [p/np.linalg.norm(p) for p in P]; n = len(V)
    return np.array([[(V[i]@V[j])**2 for j in range(n)] for i in range(n)])
def crossing(rhos, c, thr=1.5):
    """Log-log interpolated activation ratio at which the median linear-fit cost/floor first exceeds thr."""
    for i in range(len(c)-1):
        if c[i] <= thr < c[i+1]:
            return float(np.exp(np.log(rhos[i])+(np.log(thr)-np.log(c[i]))*(np.log(rhos[i+1])-np.log(rhos[i]))/(np.log(c[i+1])-np.log(c[i]))))
    return float(rhos[0]) if c[0] > thr else None
