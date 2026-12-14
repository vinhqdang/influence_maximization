#!/usr/bin/env python3
"""Pilot: repeated-greedy lookahead depth L and samples per round S.

Runs repeated-greedy (vectorized, common random numbers) with (L, S) in
{(2,4), (2,16), (2,64), (3,16), (3,64), (4,64)} on main_study_fullbudget and
real_facebook_348_fullbudget, 4 trials, at beta in {0, 0.5} and q = 0.4.
Output: results_multigraph/diagnostics/rg_lookahead_pilot.csv
"""
import os, sys, time, csv
EXP = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EXP); sys.path.insert(0, os.path.dirname(EXP))
import multiprocessing as mp
import multigraph_common as MC
from im_lab import graphs
from rerun_mfbwi_rows import TARGETS
_G={}
def job(a):
    name,L,S,t,sw,v=a
    cfg=TARGETS[name]
    if name not in _G:_G[name]=cfg.build_graph()
    G=_G[name];go,gs=graphs.group_of_map(G),graphs.group_sizes(G)
    ts=MC.context_seed(cfg.name,"trial_seed",sw,t)
    tb,qr=(v,(cfg.BETA_SWEEP_Q,)*2) if sw=='beta' else (cfg.Q_SWEEP_BETA,(v,v))
    t0=time.time()
    traj,rt=MC.run_repeatedgreedy_vec_forward(G,cfg,tb,qr,ts,sw,v,lookahead_rounds=L,num_sims=S)
    return (name,L,S,t,sw,v,MC.metrics_row(sw,v,'rg',t,traj,go,gs,rt)['time_avg_spread'],time.time()-t0)
if __name__=='__main__':
    jobs=[(n,L,S,t,sw,v) for n in ['main_study_fullbudget','real_facebook_348_fullbudget'] for (L,S) in [(2,4),(2,16),(2,64),(3,16),(3,64),(4,64)] for t in range(4) for sw,v in [('beta',0.0),('beta',0.5),('q',0.4)]]
    out=[]
    with mp.Pool(4) as p:
        for r in p.imap_unordered(job,jobs): out.append(r)
    w=csv.writer(open(os.path.join(EXP,'results_multigraph','diagnostics','rg_lookahead_pilot.csv'),'w',newline=''));w.writerow(['target','L','S','trial','sweep','param','spread','sec']);w.writerows(out)
    print('done',len(out))
