#!/usr/bin/env python
"""Device-aware runner for Experiment B (per-instance masking).

Mirrors the fixed-baseline protocol and evaluation code. Only the GAE input
masking and dropout/mask configuration handling differ from the baseline:
  - mask_mode=batch_legacy keeps the fixed-baseline masking behavior
  - mask_mode=per_instance applies independent element-wise Bernoulli masks
  - dropout and mask_rate are resolved independently from the experiment config

Outputs are written only under res_colab_exp_b/.
"""
import argparse
import csv
import json
import os
import pickle
import random
import sys
import time
import warnings
import zipfile

import dgl
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml

warnings.filterwarnings('ignore', message='To copy construct from a tensor.*')

SCRIPT_PATH = os.path.abspath(__file__)
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_PATH))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
os.chdir(REPO_ROOT)

from models.layers import GraphSAGE, ModalLoss, RankingLoss, create_dataloader  # noqa: E402
from models.noise_engineering import masked_fraction, per_instance_feature_mask  # noqa: E402
from models.rc_scorer import FdModel, naive_scorer, get_feedback_samples  # noqa: E402
from models.evaluation import evaluation  # noqa: E402
from models.train import resolve_training_config  # noqa: E402
from utils.public_functions import load_init  # noqa: E402


class LegacyUnpickler(pickle.Unpickler):
    """Read data pickles created with DGL 0.9 under DGL 2.x."""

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


def ensure_data(dataset):
    target = os.path.join('data', dataset)
    if os.path.isdir(target):
        return
    archive = target + '.zip'
    if not os.path.exists(archive):
        raise FileNotFoundError('Missing data directory and archive: %s' % archive)
    print('Extracting %s to data/' % archive)
    with zipfile.ZipFile(archive) as handle:
        handle.extractall('data')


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
    """Fixed-baseline device-aware legacy batch masking."""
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


def apply_masking_device(g, features, mask_rate, mask_mode):
    if mask_mode == 'per_instance':
        return g, per_instance_feature_mask(features, mask_rate)
    if mask_mode == 'batch_legacy':
        return data_aug_device(g, features, mask_rate)
    raise ValueError('invalid mask_mode: %r' % (mask_mode,))


class DeviceRankingLoss(RankingLoss):
    def __init__(self, rank_range, device):
        super(DeviceRankingLoss, self).__init__(rank_range)
        self.weights = self.weights.to(device)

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


def train_device(samples, config, device):
    resolved = resolve_training_config(config)
    mask_mode = resolved['mask_mode']
    mask_rate = resolved['mask_rate']
    dropout = resolved['dropout']

    batch_size = config['batch_size']
    epochs = config['epochs']
    in_dim = config['in_dim']
    hidden_dim = config['hidden_dim']
    out_dim = config['out_dim']
    num_layers = config['num_layers']
    norm = config['norm']
    aug_multiple = config['aug_multiple']

    PATIENCE = 5
    early_stop_threshold = 1e-3
    prev_loss = np.inf
    stop_count = 0

    model = GraphSAGE(
        in_dim, hidden_dim, out_dim, dropout, mask_rate, num_layers, norm
    )
    move_model(model, device)
    best_state_dict = model.state_dict()

    modal_loss = ModalLoss(config['feat_span'])
    opt = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.1, patience=5)
    dataloader = create_dataloader(samples, batch_size, shuffle=False)

    history = []
    epochs_done = 0
    for epoch in range(epochs):
        running_loss = []
        running_masked_fraction = []
        for batch_samples in dataloader:
            for _ in range(aug_multiple):
                _, graphs, inputs = batch_samples
                graphs = graphs.to(device)
                inputs = inputs.to(device)
                opt.zero_grad()
                aug_gs, aug_inputs = apply_masking_device(
                    graphs, inputs, mask_rate, mask_mode
                )
                running_masked_fraction.append(
                    masked_fraction(inputs, aug_inputs)
                )
                outputs = model(aug_gs, aug_inputs)
                loss = modal_loss(outputs, aug_inputs)
                loss.backward()
                opt.step()
                running_loss.append(loss.item())

        epochs_done = epoch + 1
        epoch_loss = float(np.mean(running_loss))
        epoch_masked_fraction = float(np.mean(running_masked_fraction))
        history.append({
            'epoch': epoch,
            'loss': epoch_loss,
            'masked_fraction': epoch_masked_fraction,
        })

        if prev_loss - epoch_loss < early_stop_threshold:
            stop_count += 1
            if stop_count == PATIENCE:
                print('Early stopping after %d epochs' % epochs_done)
                model.load_state_dict(best_state_dict)
                break
        else:
            best_state_dict = model.state_dict()
            stop_count = 0
            prev_loss = epoch_loss

        print(
            'epoch %d loss: %.6f masked_fraction: %.6f'
            % (epoch, epoch_loss, epoch_masked_fraction)
        )
        scheduler.step(epoch_loss)

    print(
        'Masking config: mask_mode=%s mask_rate=%s dropout=%s'
        % (mask_mode, mask_rate, dropout)
    )
    return model, epochs_done, history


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
    loss_df = pd.concat(
        [pd.DataFrame(res[node], columns=['timestamp', node]).set_index('timestamp')
         for node in res],
        axis=1,
    ).reset_index()
    return loss_df


def feedback_device(model, cases, samples, node_hash, config, device):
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
    criterion = DeviceRankingLoss(rank_range=samples[0][1].num_nodes(), device=device)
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
    test_df = naive_scorer(
        cases, samples, loss_df, node_hash,
        window_size=config['feedback']['window_size'], pre=0, suc=-0,
    )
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
    return fd_model, test_df, fd_test_df, res_dict, fd_epochs


def summarize_res(res_all):
    return {
        'a_at_1': float(res_all[0]),
        'a_at_3': float(res_all[2]),
        'a_at_5': float(res_all[4]),
        'avg_at_5': float(np.mean(res_all)),
        'recall_at_1_to_5': [float(value) for value in res_all],
    }


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class Tee(object):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
        return len(data)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def write_gae_history(path, history):
    with open(path, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(
            handle, fieldnames=['epoch', 'loss', 'masked_fraction']
        )
        writer.writeheader()
        writer.writerows(history)


def run_single(dataset, run_index, config, args, device, out_dir):
    if args.seed is not None and args.seed >= 0:
        set_seed(args.seed)
    resolved = resolve_training_config(config['model_param'])

    print('=== Experiment B %s run_%d ===' % (dataset, run_index))
    print('Device:', device)
    if device.type == 'cuda':
        print('GPU:', torch.cuda.get_device_name(0))
    print('torch:', torch.__version__, '| dgl:', dgl.__version__,
          '| numpy:', np.__version__)
    print('Output dir:', os.path.abspath(out_dir))
    print(
        'Config: mask_mode=%s, mask_rate=%s, dropout=%s, seed=%r' % (
            resolved['mask_mode'], resolved['mask_rate'],
            resolved['dropout'], args.seed,
        )
    )
    print(
        'Training config: train_samples_num=%r, gae_epochs=%d, '
        'feedback_epochs=%d, aug_multiple=%s' % (
            config['train_samples_num'], config['model_param']['epochs'],
            config['feedback']['epochs'],
            config['model_param']['aug_multiple'],
        )
    )

    train_samples, test_samples = load_samples_compat(config['path']['sample_dir'])
    print('load samples.')
    input_samples = (
        train_samples if config['train_samples_num'] == 'whole'
        else train_samples[:int(config['train_samples_num'])]
    )
    cases = pd.read_csv(config['path']['case_dir'])
    print('train samples num: %d, aug_multiple: %s' % (
        len(input_samples), config['model_param']['aug_multiple']
    ))

    t_start = time.time()
    model, gae_epochs, history = train_device(
        input_samples, config['model_param'], device
    )
    t_gae = time.time() - t_start
    write_gae_history(os.path.join(out_dir, 'gae_history.csv'), history)
    print('naive model trained. GAE training time: %.1fs' % t_gae)
    with open(os.path.join(out_dir, 'naive_model.pkl'), 'wb') as handle:
        pickle.dump(model, handle)

    t_eval = time.time()
    fd_model, test_df, fd_test_df, res_dict, fd_epochs = evaluate_model(
        model, cases, test_samples, config, device, eval_feedback=args.eval_feedback
    )
    t_eval = time.time() - t_eval
    t_total = time.time() - t_start

    with open(os.path.join(out_dir, 'fd_model.pkl'), 'wb') as handle:
        pickle.dump(fd_model, handle)
    test_df.to_csv(os.path.join(out_dir, 'test_df.csv'), index=False)
    fd_test_df.to_csv(os.path.join(out_dir, 'fd_test_df.csv'), index=False)
    with open(os.path.join(out_dir, 'res.json'), 'w', encoding='utf-8') as handle:
        json.dump(res_dict, handle)

    naive_summary = summarize_res(res_dict['naive_res_all'])
    fd_summary = summarize_res(res_dict['fd_res_all'])
    mean_masked_fraction = float(np.mean(
        [item['masked_fraction'] for item in history]
    )) if history else 0.0

    metrics = {
        'dataset': dataset,
        'run_index': run_index,
        'run_id': '%s_run_%d' % (dataset, run_index),
        'device': str(device),
        'gpu_name': torch.cuda.get_device_name(0) if device.type == 'cuda' else None,
        'torch': torch.__version__,
        'dgl': dgl.__version__,
        'numpy': np.__version__,
        'pandas': pd.__version__,
        'seed': args.seed,
        'seed_was_applied': bool(args.seed is not None and args.seed >= 0),
        'eval_feedback': bool(args.eval_feedback),
        'mask_mode': resolved['mask_mode'],
        'mask_rate': resolved['mask_rate'],
        'dropout': resolved['dropout'],
        'actual_masked_fraction_mean': mean_masked_fraction,
        'train_samples_num': len(input_samples),
        'gae_epochs_config': config['model_param']['epochs'],
        'gae_epochs_done': gae_epochs,
        'feedback_epochs_config': config['feedback']['epochs'],
        'feedback_epochs_done': fd_epochs,
        'aug_multiple': config['model_param']['aug_multiple'],
        'naive': naive_summary,
        'feedback': fd_summary,
        'res': res_dict,
        'avg5': {
            'naive': naive_summary['avg_at_5'],
            'fd': fd_summary['avg_at_5'],
        },
        'timings_sec': {
            'gae_train': round(t_gae, 2),
            'evaluate': round(t_eval, 2),
            'total': round(t_total, 2),
        },
    }
    with open(os.path.join(out_dir, 'metrics.json'), 'w', encoding='utf-8') as handle:
        json.dump(metrics, handle, indent=2)

    print('PASS_METRICS ' + json.dumps({
        'dataset': dataset,
        'run_index': run_index,
        'mask_mode': resolved['mask_mode'],
        'mask_rate': resolved['mask_rate'],
        'dropout': resolved['dropout'],
        'actual_masked_fraction_mean': mean_masked_fraction,
        'gae_epochs_done': gae_epochs,
        'feedback_epochs_done': fd_epochs,
        'naive': naive_summary,
        'feedback': fd_summary,
    }))
    print('Done. Artifacts in', os.path.abspath(out_dir))
    return metrics


CSV_FIELDS = [
    'dataset', 'run_index', 'seed', 'mask_mode', 'mask_rate', 'dropout',
    'actual_masked_fraction_mean', 'gae_epochs_done', 'feedback_epochs_done',
    'a_at_1_naive', 'a_at_3_naive', 'a_at_5_naive', 'avg_at_5_naive',
    'a_at_1_feedback', 'a_at_3_feedback', 'a_at_5_feedback',
    'avg_at_5_feedback',
]


def metrics_row(metrics):
    return {
        'dataset': metrics['dataset'],
        'run_index': metrics['run_index'],
        'seed': metrics['seed'],
        'mask_mode': metrics['mask_mode'],
        'mask_rate': metrics['mask_rate'],
        'dropout': metrics['dropout'],
        'actual_masked_fraction_mean': metrics['actual_masked_fraction_mean'],
        'gae_epochs_done': metrics['gae_epochs_done'],
        'feedback_epochs_done': metrics['feedback_epochs_done'],
        'a_at_1_naive': metrics['naive']['a_at_1'],
        'a_at_3_naive': metrics['naive']['a_at_3'],
        'a_at_5_naive': metrics['naive']['a_at_5'],
        'avg_at_5_naive': metrics['naive']['avg_at_5'],
        'a_at_1_feedback': metrics['feedback']['a_at_1'],
        'a_at_3_feedback': metrics['feedback']['a_at_3'],
        'a_at_5_feedback': metrics['feedback']['a_at_5'],
        'avg_at_5_feedback': metrics['feedback']['avg_at_5'],
    }


def write_metrics_csv(path, rows):
    with open(path, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description='Experiment B runner (per-instance masking)')
    parser.add_argument('--datasets', nargs='+', choices=['D1', 'D2'], default=['D1', 'D2'])
    parser.add_argument('--runs', type=int, default=5)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--out-root', default='res_colab_exp_b')
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--feedback-epochs', type=int, default=None)
    parser.add_argument('--train-samples', default=None)
    parser.add_argument('--batch-size', type=int, default=None)
    parser.add_argument('--feedback-batch-size', type=int, default=None)
    parser.add_argument('--aug-multiple', type=int, default=None)
    parser.add_argument('--mask-mode', choices=['batch_legacy', 'per_instance'], default=None)
    parser.add_argument('--mask-rate', type=float, default=None)
    parser.add_argument('--dropout', type=float, default=None)
    parser.add_argument('--seed', type=int, default=-1)
    parser.add_argument('--eval-feedback', action='store_true')
    args = parser.parse_args()

    device = resolve_device(args.device)
    out_root = os.path.abspath(args.out_root)
    if os.path.exists(out_root) and os.listdir(out_root):
        raise RuntimeError('Refusing to overwrite non-empty output directory: %s' % out_root)
    os.makedirs(out_root, exist_ok=True)
    csv_path = os.path.join(out_root, 'metrics_exp_b.csv')
    all_rows = []

    for dataset in args.datasets:
        ensure_data(dataset)
        config_path = os.path.join('config', '%s_exp_b.yaml' % dataset)
        with open(config_path, 'r', encoding='utf-8') as handle:
            config = yaml.safe_load(handle)
        if args.train_samples is not None:
            config['train_samples_num'] = (
                'whole' if str(args.train_samples).lower() == 'whole'
                else int(args.train_samples)
            )
        if args.epochs is not None:
            config['model_param']['epochs'] = args.epochs
        if args.batch_size is not None:
            config['model_param']['batch_size'] = args.batch_size
        if args.aug_multiple is not None:
            config['model_param']['aug_multiple'] = args.aug_multiple
        if args.feedback_epochs is not None:
            config['feedback']['epochs'] = args.feedback_epochs
        if args.feedback_batch_size is not None:
            config['feedback']['batch_size'] = args.feedback_batch_size
        if args.mask_mode is not None:
            config['model_param']['mask_mode'] = args.mask_mode
        if args.mask_rate is not None:
            config['model_param']['mask_rate'] = args.mask_rate
        if args.dropout is not None:
            config['model_param']['dropout'] = args.dropout

        for run_index in range(1, args.runs + 1):
            run_dir = os.path.join(out_root, dataset, 'run_%d' % run_index)
            log_path = os.path.join(out_root, dataset, 'run_%d.log' % run_index)
            if os.path.exists(run_dir):
                raise RuntimeError('Refusing to overwrite existing run: %s' % run_dir)
            os.makedirs(run_dir, exist_ok=True)

            original_stdout = sys.stdout
            with open(log_path, 'w', encoding='utf-8') as log_handle:
                sys.stdout = Tee(original_stdout, log_handle)
                try:
                    metrics = run_single(
                        dataset, run_index, config, args, device, run_dir
                    )
                finally:
                    sys.stdout.flush()
                    sys.stdout = original_stdout

            all_rows.append(metrics_row(metrics))
            write_metrics_csv(csv_path, all_rows)

    print('Done. Metrics CSV:', csv_path)
    return 0


if __name__ == '__main__':
    sys.exit(main())
