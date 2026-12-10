"""Evaluate adaptive policies with equal annotation spend and a shared planning deadline."""

import argparse
import hashlib
import json
from pathlib import Path

from threadpoolctl import threadpool_limits

from benchmark_cps_adaptive import CAP_POLICIES, office_trajectory
from benchmark_platform import cpu_model, peak_rss_kib
from riva_cert.prototype import ReplayData


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--officehome', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    raw = Path('configs/cps_final_planning_budget.json').read_bytes()
    config = json.loads(raw)
    with threadpool_limits(limits=config['threads']):
        data = ReplayData(args.officehome)
        rows = [office_trajectory(data, config, seed, method) for seed in config['seeds'] for method in CAP_POLICIES]
    args.output.write_text(json.dumps(dict(config_sha256=hashlib.sha256(raw).hexdigest(), cpu=cpu_model(),
                                      peak_rss_kib=peak_rss_kib(), trajectories=rows),
                                     separators=(',', ':'), allow_nan=False)+'\n', encoding='utf-8')
