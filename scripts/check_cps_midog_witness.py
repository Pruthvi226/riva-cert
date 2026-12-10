"""Find and independently verify a continuous rank-one witness for the archived MIDOG case."""

import argparse
from fractions import Fraction
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from benchmark_cps_joint_real import evaluate


def exact_advantage(factors, query, action, target):
    z, u = [list(map(Fraction, map(float, row))) for row in (query, action)]
    alpha = 1 + sum(x*x for x in z)
    cross = sum(x*y for x, y in zip(z, u, strict=True)) / alpha
    den = 1 + sum(x*x for x in u) - cross*cross*alpha
    scores = []
    for factor in factors:
        value = Fraction(0)
        for row in factor:
            s = list(map(Fraction, map(float, row)))
            a = sum(x*y for x, y in zip(s, z, strict=True))
            b = sum(x*y for x, y in zip(s, u, strict=True))
            value += sum(x*x for x in s) - a*a/alpha - (b-cross*a)**2/den
        scores.append(value)
    return scores[target] - max(v for i, v in enumerate(scores) if i != target)


def find_witness(design, query, budget, training_cost):
    target = 5
    z = design._query(query)
    vectors = design.vectors[design._eligible(budget, training_cost)]
    n = len(z)
    information = np.eye(n) - np.outer(z, z) / (1 + z@z)
    matrices = np.array([t.T @ t for t in design.targets])
    keep = np.arange(len(matrices)) != target
    difference = matrices[target] - matrices[keep]
    intercept = np.einsum('dij,ij->d', difference, information)
    matrices = information @ difference @ information
    bound = np.max(np.einsum('ij,ij->i', vectors, vectors))

    def advantage(u):
        return intercept - np.einsum('i,dij,j->d', u, matrices, u)/(1 + u@information@u)

    def jacobian(x):
        u = x[:-1]
        den = 1 + u@information@u
        q = matrices @ u
        return np.column_stack((-2*q/den + 2*(q@u)[:, None]*(information@u)/den**2,
                                -np.ones(len(matrices))))

    rng = np.random.default_rng(82431)
    directions = rng.normal(size=(20, n))
    starts = np.vstack([vectors, .98*np.sqrt(bound)*directions/np.linalg.norm(directions, axis=1)[:, None]])
    chosen = None
    for trial, u in enumerate(starts, 1):
        opt = minimize(lambda x: -x[-1], np.r_[u, min(advantage(u))], method='SLSQP',
                       jac=lambda x: np.r_[np.zeros(n), -1.],
                       constraints=[dict(type='ineq', fun=lambda x: bound - x[:-1]@x[:-1],
                                         jac=lambda x: np.r_[-2*x[:-1], 0.]),
                                    dict(type='ineq', fun=lambda x: advantage(x[:-1])-x[-1], jac=jacobian)],
                       options=dict(ftol=1e-12, maxiter=160))
        u = opt.x[:-1] * .99999
        if u@u <= bound and min(advantage(u)) > 1e-8:
            exact = exact_advantage(design.targets, z, u, target)
            norm_squared = sum(Fraction(float(x))**2 for x in u)
            exact_bound = max(sum(Fraction(float(x))**2 for x in v) for v in vectors)
            if exact > 0 and norm_squared <= exact_bound:
                chosen = dict(attempt=trial, target_advantage=float(exact), action_norm_squared=float(norm_squared),
                              inventory_norm_bound_squared=float(exact_bound))
                break
    finite = max(exact_advantage(design.targets, z, u, target) for u in np.vstack([np.zeros(n), vectors]))
    return dict(target=target, eligible=len(vectors), finite_margin=float(finite), continuous_witness=chosen,
                verified_arithmetic='Exact binary-float inputs evaluated as rational numbers')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('version-one', 'version-two', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        rows = evaluate('midog25', args.version_two, args.version_one, geometry_audit=find_witness,
                        seed_filter=(43,), budgets=(48,))
    args.output.write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n', encoding='utf-8')
