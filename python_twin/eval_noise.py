import numpy as np, json, os, sys
from mac2_common import *
SD = sd_curves(); LAWV = {'BW m=2': 2.0, 'BW m=4': 4.0, 'Dahl m=1': -1.0}; n_in = 0; n_tot = 0
for st in sys.argv[1:]:
    for nz in (0.01, 0.03, 0.10):
        fn = 'lintest_%s.json' % st if nz == 0.03 else 'lintest_%s_n%.2f.json' % (st, nz)
        if not os.path.exists(fn): continue
        R = json.load(open(fn))
        for lab in LAWN:
            c = [np.median([x['cost_floor'] for x in R if x['law'] == LAWV[lab] and x['rho'] == r]) for r in RHOS]; d = crossing(RHOS, c)
            sd = SD[(st, lab)]*nz/0.03; b = (rho_at(sd, 0.1), rho_at(sd, 0.01)); ok = d is not None and b[0] is not None and b[1] is not None and b[0] <= d <= b[1]
            n_in += ok; n_tot += 1
            print('%-7s noise %4.0f%%  %-9s bracket [%s, %s]  lin-test %s  %s' % (st, 100*nz, lab, '%.2f' % b[0] if b[0] else ' -- ', '%.2f' % b[1] if b[1] else ' -- ', '%.2f' % d if d else '--', 'IN' if ok else 'out'))
print('inside: %d/%d' % (n_in, n_tot))
