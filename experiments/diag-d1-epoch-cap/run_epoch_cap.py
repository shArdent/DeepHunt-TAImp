#!/usr/bin/env python
"""D1 GAE epoch-cap diagnostic runner on top of deephunt-fixed.

Each (epoch_cap, run_id) runs in a fresh subprocess. The GAE is trained for
exactly epoch_cap epochs with the fixed-baseline optimizer, loss, masking and
LR schedule; only GAE early stopping is disabled. Feedback training and
evaluation follow the fixed baseline unchanged.
"""
import argparse
import csv
import json
import os
import pickle
import random
import statistics
import subprocess
import sys
import time
import warnings
from pathlib import Path

import dgl
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml

warnings.filterwarnings('ignore', message='To copy construct from a tensor.*')

SCRIPT_PATH = Path(__file__).resolve()
REPO_ROOT = SCRIPT_PATH.parents[2]
EXPERIMENT_DIR = SCRIPT_PATH.parent

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class LegacyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == 'dgl.heterograph' and name == 'DGLHeteroGraph':
            return dgl.DGLGraph
        return super(LegacyUnpickler, self).find_class(module, name)


def load_samples_compat(filedir):
    with open(os.path.join(filedir, 'test_samples.pkl'), 'rb') as handle:
        test_samples = LegacyUnpickler(handle).load()
    with open(os.path.join(filedir, 'train_samples.pkl'), 'rb') as handle:
        train_samples = LegacyUnpickler(handle).load()
    return train_samples, test_samples


def resolve_device(name):
    if name == 'auto':
        name = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(name)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but not available')
    return device


def move_model(model, device):
    model.to(device)
    for module_name in ('encoder', 'decoder'):
        module = getattr(model, module_name, None)
        if module is not None:
            for conv in getattr(module, 'convs', []):
                conv.to(device)
    return model


def data_aug_device(g, features, mask_rate):
    p = mask_rate
    node_mask = torch.rand(g.number_of_nodes(), device=features.device) < p
    if features.device.type == 'cpu':
        dim_mask = torch.from_numpy(
            np.random.choice([0, 1], size=features.shape[-1], p=[p, 1 - p])
        ).float()
    else:
        dim_mask = (torch.rand(features.shape[-1], device=features.device) >= p).float()
    z = features * dim_mask
    z = torch.where(node_mask.unsqueeze(-1), torch.zeros_like(z), z)
    return g, z


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_gae_fixed_epochs(samples, config, device, epoch_cap):
    from models.layers import GraphSAGE, ModalLoss, create_dataloader

    batch_size = config['batch_size']
    in_dim = config['in_dim']
    hidden_dim = config['hidden_dim']
    out_dim = config['out_dim']
    dropout = mask_rate = config['noise_rate']
    num_layers = config['num_layers']
    norm = config['norm']
    aug_multiple = config['aug_multiple']

    model = GraphSAGE(
        in_dim, hidden_dim, out_dim, dropout, mask_rate, num_layers, norm
    )
    move_model(model, device)

    modal_loss = ModalLoss(config['feat_span'])
    opt = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, factor=0.1, patience=5
    )
    dataloader = create_dataloader(samples, batch_size, shuffle=False)

    history = []
    for epoch in range(epoch_cap):
        running_loss = []
        for batch_samples in dataloader:
            for _ in range(aug_multiple):
                _, graphs, inputs = batch_samples
                graphs = graphs.to(device)
                inputs = inputs.to(device)
                opt.zero_grad()
                aug_gs, aug_inputs = data_aug_device(
                    graphs, inputs, model.mask_rate
                )
                outputs = model(aug_gs, aug_inputs)
                loss = modal_loss(outputs, aug_inputs)
                loss.backward()
                opt.step()
                running_loss.append(loss.item())
        epoch_loss = float(np.mean(running_loss))
        history.append({'epoch': epoch, 'loss': epoch_loss})
        print('epoch %d loss: %s' % (epoch, epoch_loss))
        scheduler.step(epoch_loss)
    return model, history, epoch_cap


class DeviceRankingLoss(nn.Module):
    def __init__(self, rank_range, weights):
        super(DeviceRankingLoss, self).__init__()
        self.rank_range = rank_range
        self.weights = weights

    def forward(self, predicted_scores, labels):
        loss = []
        for start in range(0, len(labels), self.rank_range):
            end = start + self.rank_range
            tmp_s = predicted_scores[start:end]
            tmp_l = labels[start:end]
            tmp_s = (tmp_s - torch.min(tmp_s)) / (torch.max(tmp_s) - torch.min(tmp_s))
            tmp_s = (torch.sort(tmp_s, descending=True).values
                     - torch.mean(tmp_s[tmp_l == 1])) * self.weights
            loss.append(torch.sum(tmp_s[tmp_s > 0]))
        return torch.mean(torch.stack(loss))


def test_device(model, samples, node_hash, device):
    mse = nn.MSELoss()
    res = {node: [] for node in node_hash}
    with torch.no_grad():
        for ts, g, feats in samples:
            g = g.to(device)
            feats = feats.to(device)
            outputs = model.transform(g, feats)
            for node in node_hash:
                idx = node_hash[node]
                loss = mse(outputs[idx], feats[idx])
                res[node].append((ts, loss.item()))
    return pd.concat(
        [pd.DataFrame(res[node], columns=['timestamp', node]).set_index('timestamp')
         for node in res],
        axis=1,
    ).reset_index()


def feedback_device(model, cases, samples, node_hash, config, device):
    from models.rc_scorer import FdModel, get_feedback_samples

    epochs = config['epochs']
    print('Freeze the GAE parameters: %s' % config['frozen'])
    if config['frozen']:
        for param in model.parameters():
            param.requires_grad = False
        model.eval()
    else:
        model.train()
    model.mask_rate = config['mask_rate']
    fd_model = FdModel(model, config['window_size'], 2, 1)
    fd_model.to(device)
    move_model(fd_model.gae, device)
    weights = torch.Tensor([1.0 / i for i in range(1, samples[0][1].num_nodes() + 1)])
    criterion = DeviceRankingLoss(samples[0][1].num_nodes(), weights.to(device))
    opt = torch.optim.SGD(
        filter(lambda p: p.requires_grad, fd_model.parameters()),
        lr=config['learning_rate'],
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=5)
    dataloader = get_feedback_samples(
        cases, samples, node_hash,
        window_size=config['window_size'],
        batch_size=config['batch_size'],
    )

    best_state_dict = fd_model.state_dict()
    PATIENCE = 50
    early_stop_threshold = 1e-6
    prev_loss = np.inf
    stop_count = 0
    epochs_done = 0

    for epoch in range(epochs):
        running_loss = []
        for batched_graphs, batched_feats, batched_labels in dataloader:
            batched_graphs = batched_graphs.to(device)
            batched_feats = batched_feats.to(device)
            batched_labels = batched_labels.to(device)
            scores = fd_model(batched_graphs, batched_feats)
            loss = criterion(scores.view(-1), batched_labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
            running_loss.append(loss.item())

        epochs_done = epoch + 1
        epoch_loss = float(np.mean(running_loss))
        if prev_loss - epoch_loss < early_stop_threshold:
            stop_count += 1
            if stop_count == PATIENCE:
                print('Early stopping after %d epochs' % epochs_done)
                fd_model.load_state_dict(best_state_dict)
                break
        else:
            best_state_dict = fd_model.state_dict()
            stop_count = 0
            prev_loss = epoch_loss
        if epoch % 50 == 0:
            print('epoch %d loss: %s' % (epoch, epoch_loss))
        scheduler.step(np.mean(running_loss))
    return fd_model, epochs_done


def fd_test_device(test_cases, fd_model, samples, node_hash, window_size, device):
    from models.rc_scorer import get_feedback_samples

    fd_test_df = test_cases.copy(deep=True).reset_index(drop=True)
    dataloader = iter(get_feedback_samples(
        test_cases, samples, node_hash, window_size, batch_size=1
    ))
    fd_model.eval()
    with torch.no_grad():
        for case_id in range(len(fd_test_df)):
            batched_graphs, batched_feats, _ = next(dataloader)
            batched_graphs = batched_graphs.to(device)
            batched_feats = batched_feats.to(device)
            scores = fd_model(batched_graphs, batched_feats).tolist()
            final_score_map = {i: scores[i] for i in range(len(scores))}
            ranks = sorted(
                [(node, final_score_map[node_hash[node]]) for node in node_hash],
                key=lambda x: x[1],
                reverse=True,
            )
            for i in range(len(ranks)):
                fd_test_df.loc[case_id, 'Top%d' % (i + 1)] = '%s:%s' % ranks[i]
    return fd_test_df


def evaluate_model(model, cases, samples, config, device, eval_feedback=False):
    from models.rc_scorer import naive_scorer
    from models.evaluation import evaluation
    from utils.public_functions import load_init

    res_dict = dict()
    node_hash, _, _ = load_init(config['path']['graph_dir'])
    fd_num = config['feedback']['sample_num']
    n_cases = len(cases)
    if isinstance(fd_num, int):
        split_pos = fd_num
    elif isinstance(fd_num, float) and (0 < fd_num < 1):
        split_pos = int(n_cases * fd_num)
    else:
        raise ValueError('invalid sample_num')
    fd_cases, test_cases = cases.iloc[:split_pos], cases.iloc[split_pos:]
    print('feedback sample nums: %s; test sample nums: %s'
          % (len(fd_cases), len(test_cases)))

    print('Using the naive model / the model with default scorer for evaluation.')
    loss_df = test_device(model, samples, node_hash, device)
    test_df = naive_scorer(
        test_cases, samples, loss_df, node_hash,
        window_size=config['feedback']['window_size'], pre=0, suc=-0,
    )
    res_all = evaluation(test_df, 5)
    res_dict['naive_res_all'] = res_all.tolist()
    print('res_all: ', res_all)

    print('Using the model with feedback for evaluation.')
    fd_model, fd_epochs = feedback_device(
        model, fd_cases, samples, node_hash, config['feedback'], device
    )
    if eval_feedback:
        fd_model.eval()
    fd_test_df = fd_test_device(
        test_cases, fd_model, samples, node_hash,
        config['feedback']['window_size'], device,
    )
    res_all = evaluation(fd_test_df, 5)
    res_dict['fd_res_all'] = res_all.tolist()
    print('res_all: ', res_all)
    return fd_model, res_dict, fd_epochs


def summarize_res(res_all):
    return {
        'a_at_1': float(res_all[0]),
        'a_at_3': float(res_all[2]),
        'a_at_5': float(res_all[4]),
        'avg_at_5': float(np.mean(res_all)),
        'recall_at_1_to_5': [float(value) for value in res_all],
    }


def run_worker(args):
    from models.evaluation import evaluation  # noqa: F401 (import check)

    if args.epoch_cap is None or args.run_id is None:
        raise ValueError('--worker requires --epoch-cap and --run-id')
    os.chdir(REPO_ROOT)
    if args.seed is not None and args.seed >= 0:
        set_seed(args.seed)
    device = resolve_device(args.device)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / 'metrics.json').exists():
        raise RuntimeError('Refusing to overwrite existing run: %s' % out_dir)

    config_path = os.path.join('config', '%s.yaml' % args.dataset)
    with open(config_path, 'r', encoding='utf-8') as handle:
        config = yaml.safe_load(handle)

    print('=== Diagnostic D1 epoch cap=%d run=%d ===' % (args.epoch_cap, args.run_id))
    print('Device:', device)
    if device.type == 'cuda':
        print('GPU:', torch.cuda.get_device_name(0))
    print('torch:', torch.__version__, '| dgl:', dgl.__version__,
          '| numpy:', np.__version__)
    print('seed:', args.seed)

    train_samples, test_samples = load_samples_compat(config['path']['sample_dir'])
    input_samples = (
        train_samples if config['train_samples_num'] == 'whole'
        else train_samples[:int(config['train_samples_num'])]
    )
    cases = pd.read_csv(config['path']['case_dir'])
    print('train samples num: %d' % len(input_samples))

    t_start = time.time()
    model, history, gae_epochs = train_gae_fixed_epochs(
        input_samples, config['model_param'], device, args.epoch_cap
    )
    t_gae = time.time() - t_start
    final_gae_loss = history[-1]['loss'] if history else None
    with open(out_dir / 'gae_history.csv', 'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=['epoch', 'loss'])
        writer.writeheader()
        writer.writerows(history)

    t_eval = time.time()
    fd_model, res_dict, fd_epochs = evaluate_model(
        model, cases, test_samples, config, device, eval_feedback=args.eval_feedback
    )
    t_eval = time.time() - t_eval
    t_total = time.time() - t_start

    naive_summary = summarize_res(res_dict['naive_res_all'])
    fd_summary = summarize_res(res_dict['fd_res_all'])
    with open(out_dir / 'res.json', 'w', encoding='utf-8') as handle:
        json.dump(res_dict, handle, indent=2)

    metrics = {
        'dataset': args.dataset,
        'epoch_cap': args.epoch_cap,
        'run_id': args.run_id,
        'seed': args.seed,
        'device': str(device),
        'gpu_name': torch.cuda.get_device_name(0) if device.type == 'cuda' else None,
        'torch': torch.__version__,
        'dgl': dgl.__version__,
        'numpy': np.__version__,
        'pandas': pd.__version__,
        'gae_epochs_requested': args.epoch_cap,
        'gae_epochs_done': gae_epochs,
        'feedback_epochs_done': fd_epochs,
        'final_gae_loss': final_gae_loss,
        'naive': naive_summary,
        'feedback': fd_summary,
        'timings_sec': {
            'gae_train': round(t_gae, 2),
            'evaluate': round(t_eval, 2),
            'total': round(t_total, 2),
        },
    }
    with open(out_dir / 'metrics.json', 'w', encoding='utf-8') as handle:
        json.dump(metrics, handle, indent=2)
    print('PASS_METRICS ' + json.dumps({
        'epoch_cap': args.epoch_cap,
        'run_id': args.run_id,
        'final_gae_loss': final_gae_loss,
        'naive': naive_summary,
        'feedback': fd_summary,
        'timings_sec': metrics['timings_sec'],
    }))
    print('Done. Artifacts in', out_dir)
    return 0


SUMMARY_FIELDS = [
    'epoch_cap', 'n_runs', 'final_gae_loss_mean', 'final_gae_loss_std',
    'naive_a1_mean', 'naive_a1_std', 'naive_a3_mean', 'naive_a3_std',
    'naive_a5_mean', 'naive_a5_std', 'naive_avg5_mean', 'naive_avg5_std',
    'feedback_a1_mean', 'feedback_a1_std', 'feedback_a3_mean', 'feedback_a3_std',
    'feedback_a5_mean', 'feedback_a5_std', 'feedback_avg5_mean',
    'feedback_avg5_std', 'gae_train_sec_mean', 'gae_train_sec_std',
    'evaluate_sec_mean', 'evaluate_sec_std', 'total_sec_mean',
    'total_sec_std',
]


def mean_std(values):
    mean = statistics.mean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return round(mean, 6), round(std, 6)


def aggregate_results(out_dir, epoch_caps):
    rows = []
    for cap in epoch_caps:
        cap_dir = out_dir / 'runs' / ('epoch_%02d' % cap)
        metrics_list = []
        for path in sorted(cap_dir.glob('run_*/metrics.json')):
            with open(path, 'r', encoding='utf-8') as handle:
                metrics_list.append(json.load(handle))
        if not metrics_list:
            continue
        row = {'epoch_cap': cap, 'n_runs': len(metrics_list)}
        values = {
            'final_gae_loss': [m['final_gae_loss'] for m in metrics_list],
            'naive_a1': [m['naive']['a_at_1'] for m in metrics_list],
            'naive_a3': [m['naive']['a_at_3'] for m in metrics_list],
            'naive_a5': [m['naive']['a_at_5'] for m in metrics_list],
            'naive_avg5': [m['naive']['avg_at_5'] for m in metrics_list],
            'feedback_a1': [m['feedback']['a_at_1'] for m in metrics_list],
            'feedback_a3': [m['feedback']['a_at_3'] for m in metrics_list],
            'feedback_a5': [m['feedback']['a_at_5'] for m in metrics_list],
            'feedback_avg5': [m['feedback']['avg_at_5'] for m in metrics_list],
            'gae_train_sec': [m['timings_sec']['gae_train'] for m in metrics_list],
            'evaluate_sec': [m['timings_sec']['evaluate'] for m in metrics_list],
            'total_sec': [m['timings_sec']['total'] for m in metrics_list],
        }
        for name, vals in values.items():
            mean, std = mean_std(vals)
            row[name + '_mean'] = mean
            row[name + '_std'] = std
        rows.append(row)
    return rows


def write_summary(out_dir, rows):
    path = out_dir / 'summary_epoch_cap.csv'
    with open(path, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def fmt(mean, std):
    return '%.4f ± %.4f' % (mean, std)


def print_tables(rows):
    print('\n=== Summary epoch cap (mean ± sample std) ===')
    header = ('cap', 'runs', 'gae_loss', 'nA1', 'nA3', 'nA5', 'nAvg5',
              'fA1', 'fA3', 'fA5', 'fAvg5', 'total_s')
    print(' | '.join(header))
    print('-' * 160)
    for r in rows:
        print(' | '.join([
            str(r['epoch_cap']),
            str(r['n_runs']),
            fmt(r['final_gae_loss_mean'], r['final_gae_loss_std']),
            fmt(r['naive_a1_mean'], r['naive_a1_std']),
            fmt(r['naive_a3_mean'], r['naive_a3_std']),
            fmt(r['naive_a5_mean'], r['naive_a5_std']),
            fmt(r['naive_avg5_mean'], r['naive_avg5_std']),
            fmt(r['feedback_a1_mean'], r['feedback_a1_std']),
            fmt(r['feedback_a3_mean'], r['feedback_a3_std']),
            fmt(r['feedback_a5_mean'], r['feedback_a5_std']),
            fmt(r['feedback_avg5_mean'], r['feedback_avg5_std']),
            fmt(r['total_sec_mean'], r['total_sec_std']),
        ]))

    print('\n=== Avg@5 comparison ===')
    print('reference | Naive Avg@5 | Feedback Avg@5')
    print('Paper D1 | 0.8890 | 0.8980')
    print('Fixed Baseline T4 (early-stopped) | 0.8778 | 0.8863')
    for r in rows:
        print('epoch_cap=%d | %s | %s' % (
            r['epoch_cap'],
            fmt(r['naive_avg5_mean'], r['naive_avg5_std']),
            fmt(r['feedback_avg5_mean'], r['feedback_avg5_std']),
        ))


def run_orchestrator(args):
    os.chdir(REPO_ROOT)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = out_dir / 'runs'
    if runs_dir.exists() and any(runs_dir.iterdir()):
        raise RuntimeError('Refusing to overwrite non-empty runs directory: %s' % runs_dir)

    print('Experiment dir:', EXPERIMENT_DIR)
    print('Output dir:', out_dir)
    print('Epoch caps:', args.epochs)
    print('Runs per cap:', args.runs)
    print('Device:', args.device)
    print('Seed:', args.seed)

    for cap in args.epochs:
        cap_dir = runs_dir / ('epoch_%02d' % cap)
        cap_dir.mkdir(parents=True, exist_ok=True)
        for run_id in range(1, args.runs + 1):
            run_dir = cap_dir / ('run_%d' % run_id)
            log_path = cap_dir / ('run_%d.log' % run_id)
            if run_dir.exists():
                raise RuntimeError('Refusing to overwrite existing run: %s' % run_dir)
            run_dir.mkdir(parents=True)
            cmd = [
                sys.executable, '-u', str(SCRIPT_PATH),
                '--worker', '--dataset', args.dataset,
                '--epoch-cap', str(cap), '--run-id', str(run_id),
                '--device', args.device, '--seed', str(args.seed),
                '--out-dir', str(run_dir),
            ]
            print('=== START cap=%d run=%d ===' % (cap, run_id), flush=True)
            with open(log_path, 'w', encoding='utf-8') as log_handle:
                process = subprocess.Popen(
                    cmd,
                    cwd=str(REPO_ROOT),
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
            if returncode != 0:
                raise RuntimeError(
                    'Worker failed for cap=%d run=%d (rc=%d), see %s'
                    % (cap, run_id, returncode, log_path)
                )
            print('=== DONE cap=%d run=%d ===' % (cap, run_id), flush=True)

    rows = aggregate_results(out_dir, args.epochs)
    summary_path = write_summary(out_dir, rows)
    print_tables(rows)
    print('\nSummary CSV:', summary_path)
    return 0


def main():
    parser = argparse.ArgumentParser(description='D1 GAE epoch-cap diagnostic')
    parser.add_argument('--dataset', choices=['D1'], default='D1')
    parser.add_argument('--epochs', nargs='+', type=int, default=[3, 5, 8, 10, 12, 15])
    parser.add_argument('--runs', type=int, default=3)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=-1)
    parser.add_argument('--out-dir', default=str(EXPERIMENT_DIR))
    parser.add_argument('--eval-feedback', action='store_true')
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--epoch-cap', type=int, default=None)
    parser.add_argument('--run-id', type=int, default=None)
    args = parser.parse_args()
    if args.worker:
        return run_worker(args)
    return run_orchestrator(args)


if __name__ == '__main__':
    sys.exit(main())
