#!/usr/bin/env python
"""Run the approved five-run D1/D2 protocol for Experiment A."""
import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone

SCRIPT_PATH = os.path.abspath(__file__)
RUNNER = os.path.join(os.path.dirname(SCRIPT_PATH), 'run_exp_a.py')
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(SCRIPT_PATH)))


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def resolve_out_root():
    runs_root = os.path.join(
        REPO_ROOT, 'experiments', 'exp-a-adaptive-modalloss', 'runs'
    )
    os.makedirs(runs_root, exist_ok=True)
    return runs_root


def main():
    parser = argparse.ArgumentParser(description='Run Experiment A protocol')
    parser.add_argument('--datasets', nargs='+', default=['D1', 'D2'])
    parser.add_argument('--runs', type=int, default=5)
    parser.add_argument('--seed', type=int, default=-1)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--source-commit', default='unknown')
    args = parser.parse_args()

    os.chdir(REPO_ROOT)
    runs_root = resolve_out_root()
    orchestration_path = os.path.join(
        os.path.dirname(runs_root),
        'orchestration_%s.json' % datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'),
    )
    state = {
        'status': 'running',
        'started_at_utc': utc_now(),
        'source_commit': args.source_commit,
        'runner': RUNNER,
        'datasets': args.datasets,
        'runs_per_dataset': args.runs,
        'seed': args.seed,
        'completed': [],
        'failures': [],
    }

    def write_state():
        with open(orchestration_path, 'w', encoding='utf-8') as handle:
            json.dump(state, handle, indent=2)

    write_state()
    print('Experiment A orchestration:', orchestration_path)
    for dataset in args.datasets:
        for run_index in range(1, args.runs + 1):
            run_id = '%s_%s_run%d' % (
                datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'),
                dataset,
                run_index,
            )
            out_dir = os.path.join(runs_root, run_id)
            os.makedirs(out_dir, exist_ok=True)
            command = [
                sys.executable,
                '-u',
                RUNNER,
                '--dataset', dataset,
                '--run-index', str(run_index),
                '--run-id', run_id,
                '--out-dir', out_dir,
                '--device', args.device,
                '--seed', str(args.seed),
                '--source-commit', args.source_commit,
            ]
            print('=== START %s: %s ===' % (run_id, ' '.join(command)))
            sys.stdout.flush()

            stdout_path = os.path.join(out_dir, 'stdout.log')
            returncode = 1
            try:
                with open(stdout_path, 'w', encoding='utf-8') as log_handle:
                    process = subprocess.Popen(
                        command,
                        cwd=REPO_ROOT,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        bufsize=1,
                    )
                    assert process.stdout is not None
                    for line in process.stdout:
                        log_handle.write(line)
                        log_handle.flush()
                        sys.stdout.write(line)
                        sys.stdout.flush()
                    returncode = process.wait()
            except Exception as exc:  # noqa: BLE001
                state['failures'].append({
                    'run_id': run_id,
                    'dataset': dataset,
                    'run_index': run_index,
                    'error': repr(exc),
                })
                state['status'] = 'failed'
                write_state()
                print('=== FAILED %s: %r ===' % (run_id, exc))
                return 1

            if returncode != 0:
                state['failures'].append({
                    'run_id': run_id,
                    'dataset': dataset,
                    'run_index': run_index,
                    'returncode': returncode,
                })
                state['status'] = 'failed'
                write_state()
                print('=== FAILED %s: returncode=%d ===' % (run_id, returncode))
                return returncode

            metrics_path = os.path.join(out_dir, 'metrics.json')
            if not os.path.exists(metrics_path):
                state['failures'].append({
                    'run_id': run_id,
                    'dataset': dataset,
                    'run_index': run_index,
                    'error': 'missing metrics.json',
                })
                state['status'] = 'failed'
                write_state()
                print('=== FAILED %s: missing metrics.json ===' % run_id)
                return 1

            with open(metrics_path, 'r', encoding='utf-8') as handle:
                metrics = json.load(handle)
            state['completed'].append({
                'run_id': run_id,
                'dataset': dataset,
                'run_index': run_index,
                'gae_epochs_done': metrics['gae_epochs_done'],
                'feedback_epochs_done': metrics['feedback_epochs_done'],
                'naive_avg_at_5': metrics['naive']['avg_at_5'],
                'feedback_avg_at_5': metrics['feedback']['avg_at_5'],
            })
            write_state()
            print('=== DONE %s ===' % run_id)
            sys.stdout.flush()

    state['status'] = 'completed'
    state['finished_at_utc'] = utc_now()
    write_state()
    print('All %d runs completed.' % len(state['completed']))
    return 0


if __name__ == '__main__':
    sys.exit(main())
