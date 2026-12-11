"""Round-4 review: continuation of the L-BFGS warm-start run (pinn_warm.py lbfgs): NBLK further blocks of 5000 L-BFGS
iterations, each restarted from the end of the previous one (same collocation set and frozen causal weights as recomputed by
train_causal; L-BFGS memory reset per block), recording ln F_y, the loss terms and the trajectory distance after each block.
Run from python_twin/:  python pinn_warm_cont.py [NBLK]  -> results_softpinn/pinn_warm_lbfgs_cont.json"""
import os, sys, json, time, pickle
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, jax, jax.numpy as jnp
import pinn_soft as ps, pinn_causal as pc, og_exp_nn as ex
from og_nn import THETA_NOM
from pinn_truestates import true_states
from pinn_orbit_dist import analyse
NBLK = int(sys.argv[1]) if len(sys.argv) > 1 else 4
if __name__ == '__main__':
    t0 = time.time(); ts = true_states(2.0); d = pickle.load(open('results_softpinn/pinn_warm_lbfgs_net.pkl', 'rb'))
    net = jax.tree_util.tree_map(jnp.asarray, d['tr']['net']); lnFy = float(d['tr']['lnFy']); out = []
    pc.RATE_SCALE['fy'] = False
    for b in range(NBLK):
        r = pc.train_causal(2.0, 0, iters=0, lbfgs_iters=5000, w=(100, 100, 100, 1), causal=True, law='bw', log=1000,
                            tag='warm-lbfgs-cont%d' % (b+1), net0=net, lnFy0=lnFy)
        net = r['tr']['net']; lnFy = float(r['tr']['lnFy'])
        pk = 'results_softpinn/pinn_warm_lbfgs_cont%d_net.pkl' % (b+1)
        pickle.dump(dict(tr=jax.tree_util.tree_map(np.asarray, r['tr']), freqs=np.asarray(r['freqs']), scales=(float(r['scales'][0]), np.asarray(r['scales'][1])),
                         A=r['A'], rho=2.0, seed=0, law='bw'), open(pk, 'wb'))
        dd = analyse(pk, ts); h = r['hist'][-1]
        rec = dict(block=b+1, lbfgs_total=5000*(b+2), lnFy_err=lnFy-THETA_NOM[3], loss=h['loss'], eom=h['eom'], cmp=h['cmp'], rate=h['rate'], data=h['data'],
                   e_u=dd['e_u'], e_d=dd['e_d'], e_z_lamhat=dd['e_z_lamhat'], lam_hat=dd['lam_hat'], secs=time.time()-t0)
        out.append(rec); json.dump(out, open('results_softpinn/pinn_warm_lbfgs_cont.json', 'w'), indent=1)
        print('BLOCK %d (%d L-BFGS its in all): lnFy err %+.4f  loss %.3e  data %.3f | e_u %.3f e_delta %.3f e_z %.3f  (%.0f min)' % (
            b+1, rec['lbfgs_total'], rec['lnFy_err'], rec['loss'], rec['data'], rec['e_u'], rec['e_d'], rec['e_z_lamhat'], rec['secs']/60), flush=True)
