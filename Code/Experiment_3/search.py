"""Fixed-quintic search using an equal-matrix empirical spectrum distribution."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from Experiment_3.polynomial import polynomial, safety, interval_error
from tables_io import save_tables


def empirical_loss(coefficients, singular, weights, steps=5):
    values = singular.copy()
    with np.errstate(over='ignore', invalid='ignore'):
        for _ in range(steps):
            values = polynomial(values, coefficients)
        loss = float(np.sum(weights * np.square(values - 1)))
    return loss if np.isfinite(loss) else float('inf')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('distribution', choices=['uniform','init','empirical'])
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    out = args.output or Path("runs/Experiment_3/search") / args.distribution
    out.mkdir(parents=True, exist_ok=False)
    if args.distribution == "uniform":
        from scipy.special import roots_legendre
        x, w = roots_legendre(4096)
        args.spectra = out / "uniform.npz"
        np.savez(args.spectra, singular=.001+(x+1)*.999/2, weights=w/2)
    else:
        args.spectra = Path(__file__).with_name(args.distribution + ".npz")
    with np.load(args.spectra) as data:
        singular, weights = data["singular"], data["weights"]
    assert singular.ndim == 1 and singular.shape == weights.shape
    assert np.all(np.isfinite(singular)) and np.all((singular > 0) & (singular <= 1))
    assert np.all(weights > 0) and abs(weights.sum()-1) < 1e-12
    label = args.distribution.title()
    references = [('jordan', (3.4445,-4.775,2.0315)), ('cubic',(1.5,-.5,0)),
                  ('convergent_quintic',(15/8,-10/8,3/8)), ('fixed_point_lambda_0.75',(2.25,-2,.75))]
    def describe(name, coefficients, **metadata):
        violation, bounds = safety(coefficients)
        a,b,c = map(float, coefficients)
        return dict(name=name,a=a,b=b,c=c,loss=empirical_loss(coefficients,singular,weights),
                    feasible=violation<=1e-10,constraint_violation=violation,**bounds,**metadata)
    rows = [describe(name,co,source='reference') for name,co in references]
    config = dict(spectra=str(Path(args.spectra).resolve()),
                  spectra_sha256=hashlib.sha256(Path(args.spectra).read_bytes()).hexdigest(),
                  K=5,weighting='equal matrix, equal singular value within each matrix',
                  a_min=np.arange(1,6.01,.25).tolist(),seeds=[0,1,2,3],max_evaluations=3000,
                  B=1.25,minimum_ratio=.1,normalization_epsilon=1e-7)
    if args.distribution == "uniform":
        config["weighting"] = "Gauss-Legendre quadrature on [0.001, 1]"
    save_tables(out,rows,config=config)
    for a_min in config['a_min']:
        for seed in config['seeds']:
            bounds=[(a_min,6),(-10,0),(0,6)]
            low,high=np.asarray(bounds).T
            free=np.flatnonzero(high>low)
            population=15*len(free)
            initial=np.random.RandomState(seed).uniform(size=(population,3))
            initial=low+initial*(high-low)
            applicable=[co for _,co in references if all(lo<=v<=hi for v,(lo,hi) in zip(co,bounds))]
            for index,co in enumerate(applicable):initial[index]=co
            def expand(values):
                co=low.copy();co[free]=values;return co
            def objective(values):
                co=expand(values)
                violation,_=safety(co)
                if violation>0:return 1e3+1e4*violation
                return empirical_loss(co,singular,weights)
            result=differential_evolution(objective,[bounds[i] for i in free],seed=seed,
                                          popsize=15,maxiter=3000//population-1,
                                          init=initial[:,free],polish=False,tol=0,atol=0,workers=1)
            co=expand(result.x)
            row=describe(f'{label}_a{a_min:g}_seed{seed}',co,source='search',a_min=a_min,
                         seed=seed,evaluations=result.nfev,solver_message=str(result.message))
            rows.append(row);save_tables(out,rows,config=config)
            print(f"a_min={a_min:g} seed={seed} feasible={row['feasible']} loss={row['loss']:.9g}",flush=True)
    feasible=[r for r in rows if r['source']=='search' and r['feasible']]
    front=[r for r in feasible if not any(o['a']>=r['a'] and o['loss']<=r['loss'] and
                                         (o['a']>r['a'] or o['loss']<r['loss']) for o in feasible)]
    selected=[]
    if front:
        best=min(front,key=lambda r:r['loss'])
        selected.append(dict(best,label=label+'-A',selection='minimum_fit_loss'))
        eligible=[r for r in front if r['loss']<=rows[0]['loss']]
        if eligible:
            fast=max(eligible,key=lambda r:r['a'])
            if fast['name']!=best['name']:
                selected.append(dict(fast,label=label+'-B',selection='maximum_a_under_Muon_fit_loss'))
    for row in selected:
        row['original_interval_J5']=interval_error([row[k] for k in ('a','b','c')])[0]
    result=dict(frozen_utc=datetime.now(timezone.utc).isoformat(),status='frozen_before_holdout_evaluation',
                objective='mean over matrices of mean squared singular-value error after five steps',
                config=config,references=rows[:4],pareto_front=front,selected=selected,
                trials=len(rows)-4,feasible_trials=len(feasible),
                evaluations=sum(r.get('evaluations',0) for r in rows),
                holdout_used_for_search_or_selection=False)
    if args.distribution == "uniform" and selected:
        result["objective"] = "Uniform mean squared error after five steps"
        co = [selected[0][k] for k in ("a", "b", "c")]
        result["quadrature_checks"] = {}
        for n in (8192, 16384):
            x, w = roots_legendre(n)
            loss = empirical_loss(co, .001+(x+1)*.999/2, w/2)
            assert abs(loss-selected[0]["loss"]) < 1e-9
            result["quadrature_checks"][n] = loss
    (out/'frozen-coefficients.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({'selected':selected,'evaluations':result['evaluations']},indent=2))


if __name__=='__main__':main()
