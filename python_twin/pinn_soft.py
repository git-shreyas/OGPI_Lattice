import os, sys, time, json
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
import og_exp_nn as ex
from og_nn import *

M_ = ex._M; ND = M_['ndof']; NB = M_['nb']; S5 = [0,4,8,10,6]; T = 4.0; FS = 200.0
ISJ = np.where(M_['isj']==1)[0]; NJ = len(ISJ); NW = 25
ALPHA_ = ALPHA
# ---- known physics (all physical parameters except F_y are known, as in the operator-guided experiment) ----
kb, kj_all, Fy_nom, xi = params_from_theta(M_, THETA_NOM)
KJ = kj_all[ISJ]; KB = kb; 
Kdamp = init_tangent(M_['X'], M_['conn'], M_['dofmap'], M_['L0'], kb, M_['isj'], kj_all, Fy_nom, ALPHA, np.array([2.0]), ND)
Cdamp, _ = rayleigh(Kdamp, M_['M'], xi)
Mdiag = M_['M']; R_inf = M_['r']
X = M_['X']; CONN = M_['conn']; DOFMAP = M_['dofmap']; L0 = M_['L0']
# bar elongation as a function of u (12): index tables (fixed nodes -> zero displacement)
def make_elong():
    idx = np.zeros((NB,4),dtype=np.int64); msk = np.zeros((NB,4))
    for e,(i,j) in enumerate(CONN):
        for a,(n,c) in enumerate(((i,0),(i,1),(j,0),(j,1))):
            d = DOFMAP[n,c]
            if d>=0: idx[e,a]=d; msk[e,a]=1.0
    return jnp.array(idx), jnp.array(msk)
IDX, MSK = make_elong(); Xj = jnp.array(X); CONNj = jnp.array(CONN); L0j = jnp.array(L0)
def elong(u):
    ux = u[IDX]*MSK
    vx = Xj[CONNj[:,1],0]+ux[:,2]-Xj[CONNj[:,0],0]-ux[:,0]
    vy = Xj[CONNj[:,1],1]+ux[:,3]-Xj[CONNj[:,0],1]-ux[:,1]
    return jnp.sqrt(vx*vx+vy*vy)-L0j
KBj = jnp.array(KB); KJj = jnp.array(KJ); ISJj = jnp.array(ISJ); Mj = jnp.array(Mdiag); Cj = jnp.array(Cdamp); Rj = jnp.array(R_inf)
# ---- closure (same function as hlaw's neural branch) ----
def hclos(P, z, s):
    o = P[24]
    for k in range(6):
        o = o + P[18+k]*jnp.tanh(P[2*k]*z+P[2*k+1]*s+P[12+k])
    g = 1.5*jnp.tanh(z*o/1.5)
    return (1.0-s*z)*jnp.exp(g)
# ---- ground motion (known, deterministic) on a fine grid, linear interpolation ----
def ag_interp(A, off=0.0, dtg=0.0005):
    tg = np.arange(int(round(T/dtg))+1)*dtg; ag = ex.excitation(tg, A, off=off) if hasattr(ex,'excitation') else None
    return jnp.array(tg), jnp.array(ag)
# ---- measurement chain as a matrix: decimate (already at 200 Hz) + zero-phase FIR with reflect padding ----
def fir_matrix(n, fs=FS, fc=25.0, ntap=101):
    h = fir_lowpass(fs, fc, ntap); p = (ntap-1)//2; W = np.zeros((n,n))
    for k in range(n):
        for j,hk in enumerate(h):
            idx = k+j-p
            if idx<0: idx=-idx
            if idx>n-1: idx=2*(n-1)-idx
            W[k,idx]+=hk
    return jnp.array(W)
NT = int(round(T*FS))+1; WF = fir_matrix(NT); TS = jnp.array(np.arange(NT)/FS)
# ---- network ----
def init_net(key, width=96, depth=3, nfreq=40, fmax=30.0, fmin=0.3):
    freqs = jnp.exp(jnp.linspace(jnp.log(fmin), jnp.log(fmax), nfreq))
    sizes = [2*nfreq+1]+[width]*depth+[ND+2*NJ]; params = []
    for i in range(len(sizes)-1):
        key,k1 = jax.random.split(key); W = jax.random.normal(k1,(sizes[i],sizes[i+1]))*np.sqrt(1.0/sizes[i]); params.append((W,jnp.zeros(sizes[i+1])))
    return params, freqs
def raw_net(params, freqs, t):
    ph = 2*jnp.pi*freqs*t; x = jnp.concatenate([jnp.sin(ph),jnp.cos(ph),jnp.array([t/T])])
    for W,b in params[:-1]: x = jnp.tanh(x@W+b)
    W,b = params[-1]; return x@W+b
RAMP = 0.25
def states(params, freqs, scales, t):
    us, dys = scales; r = raw_net(params,freqs,t); s = jnp.tanh(t/RAMP)
    u = us*s*s*r[:ND]; dj = dys*s*s*r[ND:ND+NJ]; z = s*r[ND+NJ:]
    return jnp.concatenate([u,dj,z])
def d1(f): return lambda t: jax.jvp(f,(t,),(jnp.ones_like(t),))[1]
SIGN = {'v0': 0.05}          # sign-smoothing rate in delta_y per second (0.05 in all runs to 12 Dec 2026; run_pinn7.py sets 1.6, the closure's)
def loss_terms(params, freqs, scales, P, lnFy, tc, ag_c, ts_d, yd_f, sig, ag_d):
    Fy = jnp.exp(lnFy)
    f = lambda t: states(params,freqs,scales,t)
    f1 = d1(f); f2 = d1(f1)
    # collocation residuals
    S_ = jax.vmap(f)(tc); S1 = jax.vmap(f1)(tc); S2 = jax.vmap(f2)(tc)
    u = S_[:,:ND]; v = S1[:,:ND]; a = S2[:,:ND]; dj = S_[:,ND:ND+NJ]; djd = S1[:,ND:ND+NJ]; z = S_[:,ND+NJ:]; zd = S1[:,ND+NJ:]
    el = jax.vmap(elong)(u); Jel = jax.vmap(jax.jacfwd(elong))(u)       # (n,NB), (n,NB,ND)
    N = KBj*el
    N = N.at[:,ISJj].set(KBj[ISJj]*(el[:,ISJj]-dj))
    force = jnp.einsum('nbd,nb->nd',Jel,N)
    res_eom = (Mj*a+v@Cj.T+force+Mj*Rj*ag_c[:,None])/(Mj*0.5*(jnp.sqrt(jnp.mean(yd_f**2))))   # scaled by M * typical accel
    res_cmp = (KBj[ISJj]*(el[:,ISJj]-dj)-ALPHA_*KJj*dj-(1.0-ALPHA_)*Fy*z)/Fy_nom
    dy = Fy/KJj; v0 = SIGN['v0']*dy
    s = djd/jnp.sqrt(djd**2+v0**2)
    res_rate = (zd-djd/dy*hclos_v(P,z,s))/30.0
    # initial conditions are hard-wired through the ramp; data loss at 200 Hz
    fd = jax.vmap(f2)(ts_d)[:,:ND]; S5j = jnp.array(S5); ya = (fd[:,S5j]+ag_d[:,None]*Rj[S5j]).T          # (5,NT) total acceleration
    yf = ya@WF.T
    res_data = (yf-yd_f)/sig[:,None]
    return jnp.mean(res_eom**2), jnp.mean(res_cmp**2), jnp.mean(res_rate**2), jnp.mean(res_data**2)
def hbw(P, z, s):
    w = s*z; sg = 0.5*(w/jnp.sqrt(w*w+1e-4)+1.0)
    return 1.0-z*z*sg
LAW = {'mode':'nn'}
def hlaw_sel(P, z, s): return hbw(P,z,s) if LAW['mode']=='bw' else hclos(P,z,s)
hclos_v = jax.vmap(jax.vmap(hlaw_sel,in_axes=(None,0,0)),in_axes=(None,0,0))

# ================================================================= training
OFF_H = 0.37; ALL = list(range(12)); UNM = [i for i in ALL if i not in S5]
def sim_np(p, A, outidx, off=0.0):
    # round-3 fix: re-simulate with the law the run was given (true Bouc-Wen law if LAW['mode']=='bw', else the closure);
    # before 4 Dec 2026 the closure was always used, so true-law runs were scored with untrained weights (see reeval_truelaw.py)
    th = THETA_NOM.copy(); th[3] = p[0]
    nbw = np.array([2.0]) if LAW['mode'] == 'bw' else np.r_[0.0, p[1:1+NW]]
    return ex.model_output(th, A, outidx, off=off, nbw=nbw)
def evaluate_sim(p, rho):
    out = {}
    for tag,(off,mult) in {'heldout':(OFF_H,1.0),'x2amp':(OFF_H,2.0)}.items():
        Ah = ex.amplitude(rho,off)*mult; Yt = ex.truth_data(THETA_NOM,Ah,off=off); Yp = sim_np(p,Ah,ALL,off)
        out[tag] = float(np.linalg.norm(Yp-Yt)/np.linalg.norm(Yt)); out[tag+'_unmeasured'] = float(np.linalg.norm((Yp-Yt)[UNM])/np.linalg.norm(Yt[UNM]))
    return out
def adam_init(tree): return jax.tree_util.tree_map(jnp.zeros_like,tree), jax.tree_util.tree_map(jnp.zeros_like,tree)
def train(rho, seed, iters=6000, ncol=2048, lr0=2e-3, lr1=1e-4, w=(1.0,1.0,1.0,1.0), width=96, depth=3, log=500, verbose=True, tag='', fy_bound=None, law='nn'):
    LAW['mode'] = law
    rng = np.random.default_rng(1000+seed); A = ex.amplitude(rho); Yc = ex.truth_data(THETA_NOM,A); sig_all = ex.noise_sigma(Yc)
    Yd = (Yc+sig_all[:,None]*rng.standard_normal(Yc.shape))[S5]; dFy = rng.choice([-1,1])*rng.uniform(0.15,0.35); w0 = rng.normal(0,0.1,NW)
    sig = jnp.array(sig_all[S5]); yd = jnp.array(Yd)
    tg, ag = ag_interp(A); ag_d = jnp.interp(TS, tg, ag)
    a_rms = float(np.sqrt(np.mean(Yd**2))); us = a_rms/(2*np.pi*5.0)**2; scales = (us, jnp.array(Fy_nom/KJ))
    key = jax.random.PRNGKey(seed); params, freqs = init_net(key,width,depth)
    tr = dict(net=params, P=jnp.array(w0), lnFy=jnp.array(THETA_NOM[3]+dFy))
    def total(tr, tc):
        ag_c = jnp.interp(tc, tg, ag)
        a,b,c,d = loss_terms(tr['net'],freqs,scales,tr['P'],tr['lnFy'],tc,ag_c,TS,yd,sig,ag_d)
        return w[0]*a+w[1]*b+w[2]*c+w[3]*d, (a,b,c,d)
    vg = jax.jit(jax.value_and_grad(total,has_aux=True))
    m1, m2 = adam_init(tr); hist = []; t0 = time.time(); b1, b2, eps = 0.9, 0.999, 1e-8
    key2 = jax.random.PRNGKey(10_000+seed)
    for it in range(1, iters+1):
        key2, k = jax.random.split(key2); tc = jax.random.uniform(k,(ncol,),minval=0.0,maxval=T)
        (L,aux),g = vg(tr,tc)
        lr = lr0*(lr1/lr0)**(it/iters)
        m1 = jax.tree_util.tree_map(lambda m,gg: b1*m+(1-b1)*gg,m1,g); m2 = jax.tree_util.tree_map(lambda m,gg: b2*m+(1-b2)*gg*gg,m2,g)
        tr_new = jax.tree_util.tree_map(lambda p,m,v: p-lr*(m/(1-b1**it))/(jnp.sqrt(v/(1-b2**it))+eps),tr,m1,m2)
        if law=='bw': tr_new['P']=tr['P']
        tr = tr_new
        if fy_bound is not None: tr['lnFy']=jnp.clip(tr['lnFy'],THETA_NOM[3]-fy_bound,THETA_NOM[3]+fy_bound)
        if it%log==0 or it==1:
            rec = dict(it=it,loss=float(L),eom=float(aux[0]),cmp=float(aux[1]),rate=float(aux[2]),data=float(aux[3]),lnFy_err=float(tr['lnFy']-THETA_NOM[3]),secs=time.time()-t0); hist.append(rec)
            if verbose: print('%s it %5d  loss %.3e  eom %.2e cmp %.2e rate %.2e data %.2e  lnFy err %+.3f  (%.0fs)'%(tag,it,rec['loss'],rec['eom'],rec['cmp'],rec['rate'],rec['data'],rec['lnFy_err'],rec['secs']),flush=True)
    p = np.r_[float(tr['lnFy']), np.array(tr['P'])]
    return dict(p=p, hist=hist, Yd=Yd, A=A, secs=time.time()-t0, rho=rho, seed=seed)
