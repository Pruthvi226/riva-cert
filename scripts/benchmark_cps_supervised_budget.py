"""Repeat the frozen deadline test with an independently timed optimizer worker."""

import argparse
import hashlib
import json
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
from threading import Thread
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from benchmark_cps_adaptive import CAP_POLICIES, capped_plan, office_trajectory
from benchmark_platform import cpu_model, peak_rss_kib
from riva_cert.acquisition.inventory_batches import BatchDesign
from riva_cert.prototype import ReplayData


def worker(config):
    def send(status, value=None):
        print(json.dumps([status, value]), flush=True)

    with threadpool_limits(limits=config['threads']):
        send('ready')
        for line in sys.stdin:
            method, precision, targets, actions = json.loads(line)
            start = perf_counter()
            design = BatchDesign(np.array(precision), np.array(targets), np.array(actions), np.ones(len(actions), dtype=int))
            result = capped_plan(method, design, config, start, report=lambda row: send('candidate', row))
            send('done', result)


class SupervisedPlanner:
    def __init__(self, config):
        self.config = config
        self.process = self.responses = None

    def _launch(self):
        config = Path('configs/cps_final_planning_budget.json').resolve()
        self.process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), '--worker', str(config)],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding='utf-8',
                                        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        process, responses = self.process, Queue()
        self.responses = responses

        def collect():
            for line in process.stdout:
                responses.put(json.loads(line))
            responses.put(('closed', None))

        Thread(target=collect, daemon=True).start()
        try:
            first, _ = responses.get(timeout=30)
        except Empty:
            first = None
        if first != 'ready':
            self.close()
            raise RuntimeError('Optimizer worker did not start')

    def close(self):
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            self.process.stdin.close()
            self.process.stdout.close()
            self.process = self.responses = None

    def plan(self, method, precision, targets, actions, fallback):
        setup = perf_counter()
        if self.process is None:
            self._launch()
        startup_ms = (perf_counter()-setup)*1000
        start = perf_counter()
        deadline = start+self.config['planning_ms']/1000
        request = [method, precision.tolist(), [a.tolist() for a in targets], actions.tolist()]
        self.process.stdin.write(json.dumps(request)+'\n')
        self.process.stdin.flush()
        best, accepted, complete = dict(ties=[fallback], evaluated=0), None, False
        while (remaining := deadline-perf_counter()) > 0:
            try:
                status, row = self.responses.get(timeout=remaining)
            except Empty:
                break
            if status == 'closed':
                raise RuntimeError('Optimizer worker shut down before returning a result')
            arrived = perf_counter()
            complete = status == 'done'
            if arrived <= deadline:
                best, accepted = row, (arrived-start)*1000
            if complete:
                break
        stopped = perf_counter()
        if not complete:
            self.close()
        cleanup_ms = (perf_counter()-stopped)*1000
        return best, dict(optimizer_ms=(stopped-start)*1000, accepted_ms=accepted,
                          startup_ms=startup_ms, cleanup_ms=cleanup_ms, completed=complete)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', type=Path)
    parser.add_argument('--officehome', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.worker:
        worker(json.loads(args.worker.read_text(encoding='utf-8')))
        sys.exit(0)
    if args.officehome is None or args.output is None:
        parser.error('--officehome and --output are required')
    raw = Path('configs/cps_final_planning_budget.json').read_bytes()
    config = json.loads(raw)
    with threadpool_limits(limits=config['threads']):
        data = ReplayData(args.officehome)
        rows = []
        for seed in config['seeds']:
            for method in CAP_POLICIES:
                supervisor = SupervisedPlanner(config)
                try:
                    rows.append(office_trajectory(data, config, seed, method, supervisor=supervisor))
                finally:
                    supervisor.close()
    args.output.write_text(json.dumps(dict(config_sha256=hashlib.sha256(raw).hexdigest(), cpu=cpu_model(),
                                      parent_peak_rss_kib=peak_rss_kib(), trajectories=rows),
                                     separators=(',', ':'), allow_nan=False)+'\n', encoding='utf-8')
