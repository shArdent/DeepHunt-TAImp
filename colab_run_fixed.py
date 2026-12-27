#!/usr/bin/env python
"""Device-aware runner for the deephunt-fixed baseline (Colab T4 / CPU).

This mirrors the fixed repository logic:
  Fix A: GraphSAGE encoder/decoder use nn.ModuleList (from repo code)
  Fix B: GAE is in eval/no_grad mode while frozen; fd_test runs eval + no_grad
  Fix C: single split point; D2 has 39 feedback + 94 test cases

Only device placement is added relative to the repo code.  Original choices
(ModalLoss, RankingLoss, augmentation, SGD in feedback) are intentionally kept.
"""
import argparse
import json
import os
import pickle
import random
import sys
import time

import dgl
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from tqdm import tqdm

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
os.chdir(REPO_ROOT)

from models.layers import GraphSAGE, ModalLoss, RankingLoss, create_dataloader  # noqa: E402
from models.rc_scorer import FdModel, naive_scorer, get_feedback_samples  # noqa: E402
from models.evaluation import evaluation  # noqa: E402
from utils.public_functions import load_init  # noqa: E402


class LegacyUnpickler(pickle.Unpickler):
    """Read data pickles created with DGL 0.9 under DGL 2.x."""

    def find_class(self, module, name):
        if module == 'dgl.heterograph' and name == 'DGLHeteroGraph':
            return dgl.DGLGraph
        return super(LegacyUnpickler, self).find_class(module, name)


def load_samples_compat(filedir):
    with open(os.path.join(filedir, 'test_samples.pkl'), 'rb') as f:
        test_samples = LegacyUnpickler(f).load()
    with open(os.path.join(filedir, 'train_samples.pkl'), 'rb') as f:
        train_samples = LegacyUnpickler(f).load()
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
            tmp_s = (torch.sort(tmp_s, descending=True).values - torch.mean(tmp_s[tmp_l == 1])) * self.weights
            loss.append(torch.sum(tmp_s[tmp_s > 0]))
        return torch.mean(torch.stack(loss))


def train_device(samples, config, device):
    batch_size = config['batch_size']
    epochs = config['epochs']
    in_dim = config['in_dim']
    hidden_dim = config['hidden_dim']
    out_dim = config['out_dim']
    dropout = mask_rate = config['noise_rate']
    num_layers = config['num_layers']
    norm = config['norm']
    aug_multiple = config['aug_multiple']

    PATIENCE = 5
    early_stop_threshold = 1e-3
    prev_loss = np.inf
    stop_count = 0

    model = GraphSAGE(in_dim, hidden_dim, out_dim, dropout, mask_rate, num_layers, norm)
    move_model(model, device)
    best_state_dict = model.state_dict()

    modal_loss = ModalLoss(config['feat_span'])
    opt = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.1, patience=5)
    dataloader = create_dataloader(samples, batch_size, shuffle=False)

    epochs_done = 0
    for epoch in tqdm(range(epochs)):
        running_loss = []
        for batch_samples in dataloader:
            for _ in range(aug_multiple):
                _, graphs, inputs = batch_samples
                graphs = graphs.to(device)
                inputs = inputs.to(device)
                opt.zero_grad()
                aug_gs, aug_inputs = data_aug_device(graphs, inputs, model.mask_rate)
                outputs = model(aug_gs, aug_inputs)
                loss = modal_loss(outputs, aug_inputs)
                loss.backward()
                opt.step()
                running_loss.append(loss.item())
        epochs_done = epoch + 1
        epoch_loss = float(np.mean(running_loss))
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
        if epoch % 50 == 0:
            print('epoch %d loss: %s' % (epoch, epoch_loss))
        scheduler.step(np.mean(running_loss))
    return model, epochs_done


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
        [pd.DataFrame(res[node], columns=['timestamp', node]).set_index('timestamp') for node in res],
        axis=1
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
    opt = torch.optim.SGD(filter(lambda p: p.requires_grad, fd_model.parameters()),
                          lr=config['learning_rate'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=5)
    dataloader = get_feedback_samples(cases, samples, node_hash,
                                      window_size=config['window_size'],
                                      batch_size=config['batch_size'])

    best_state_dict = fd_model.state_dict()
    PATIENCE = 50
    early_stop_threshold = 1e-6
    prev_loss = np.inf
    stop_count = 0
    epochs_done = 0

    for epoch in tqdm(range(epochs)):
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
    dataloader = iter(get_feedback_samples(test_cases, samples, node_hash, window_size, batch_size=1))
    fd_model.eval()
    with torch.no_grad():
        for case_id in range(len(fd_test_df)):
            batched_graphs, batched_feats, _ = next(dataloader)
            batched_graphs = batched_graphs.to(device)
            batched_feats = batched_feats.to(device)
            scores = fd_model(batched_graphs, batched_feats).tolist()
            final_score_map = {i: scores[i] for i in range(len(scores))}
            ranks = sorted([(node, final_score_map[node_hash[node]]) for node in node_hash],
                           key=lambda x: x[1], reverse=True)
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
    print('feedback sample nums: %s; test sample nums: %s' % (len(fd_cases), len(test_cases)))

    print('Using the naive model / the model with default scorer for evaluation.')
    loss_df = test_device(model, samples, node_hash, device)
    test_df = naive_scorer(test_cases, samples, loss_df, node_hash,
                           window_size=config['feedback']['window_size'], pre=0, suc=-0)
    res_all = evaluation(test_df, 5)
    test_df = naive_scorer(cases, samples, loss_df, node_hash,
                           window_size=config['feedback']['window_size'], pre=0, suc=-0)
    res_dict['naive_res_all'] = res_all.tolist()
    print('res_all: ', res_all)

    print('Using the model with feedback for evaluation.')
    fd_model, fd_epochs = feedback_device(model, fd_cases, samples, node_hash, config['feedback'], device)
    if eval_feedback:
        fd_model.eval()
    fd_test_df = fd_test_device(test_cases, fd_model, samples, node_hash,
                                config['feedback']['window_size'], device)
    res_all = evaluation(fd_test_df, 5)
    res_dict['fd_res_all'] = res_all.tolist()
    print('res_all: ', res_all)
    return fd_model, test_df, fd_test_df, res_dict, fd_epochs


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser(description='Device-aware deephunt-fixed runner')
    parser.add_argument('--dataset', choices=['D1', 'D2'], default='D1')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--config', default=None)
    parser.add_argument('--out-dir', default=None)
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--feedback-epochs', type=int, default=None)
    parser.add_argument('--train-samples', default=None)
    parser.add_argument('--batch-size', type=int, default=None)
    parser.add_argument('--feedback-batch-size', type=int, default=None)
    parser.add_argument('--aug-multiple', type=int, default=None)
    parser.add_argument('--noise-rate', type=float, default=None)
    parser.add_argument('--seed', type=int, default=-1)
    parser.add_argument('--eval-feedback', action='store_true')
    args = parser.parse_args()

    if args.seed is not None and args.seed >= 0:
        set_seed(args.seed)
    device = resolve_device(args.device)
    print('Device:', device)
    if device.type == 'cuda':
        print('GPU:', torch.cuda.get_device_name(0))
    print('torch:', torch.__version__, '| dgl:', dgl.__version__, '| numpy:', np.__version__)

    config_path = args.config or os.path.join('config', '%s.yaml' % args.dataset)
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    if args.train_samples is not None:
        config['train_samples_num'] = ('whole' if str(args.train_samples).lower() == 'whole'
                                       else int(args.train_samples))
    if args.epochs is not None:
        config['model_param']['epochs'] = args.epochs
    if args.batch_size is not None:
        config['model_param']['batch_size'] = args.batch_size
    if args.aug_multiple is not None:
        config['model_param']['aug_multiple'] = args.aug_multiple
    if args.noise_rate is not None:
        config['model_param']['noise_rate'] = args.noise_rate
    if args.feedback_epochs is not None:
        config['feedback']['epochs'] = args.feedback_epochs
    if args.feedback_batch_size is not None:
        config['feedback']['batch_size'] = args.feedback_batch_size

    out_dir = args.out_dir or os.path.join('res_colab_fixed', args.dataset)
    os.makedirs(out_dir, exist_ok=True)
    print('Output dir:', os.path.abspath(out_dir))
    print('Config: train_samples_num=%r, gae_epochs=%d, feedback_epochs=%d, seed=%r' % (
        config['train_samples_num'], config['model_param']['epochs'],
        config['feedback']['epochs'], args.seed))

    train_samples, test_samples = load_samples_compat(config['path']['sample_dir'])
    print('load samples.')
    input_samples = (train_samples if config['train_samples_num'] == 'whole'
                     else train_samples[:int(config['train_samples_num'])])
    cases = pd.read_csv(config['path']['case_dir'])
    print('train samples num: %d, aug_multiple: %s' % (
        len(input_samples), config['model_param']['aug_multiple']))

    t_start = time.time()
    model, gae_epochs = train_device(input_samples, config['model_param'], device)
    t_gae = time.time() - t_start
    print('naive model trained. GAE training time: %.1fs' % t_gae)
    with open(os.path.join(out_dir, 'naive_model.pkl'), 'wb') as f:
        pickle.dump(model, f)

    t_eval = time.time()
    fd_model, test_df, fd_test_df, res_dict, fd_epochs = evaluate_model(
        model, cases, test_samples, config, device, eval_feedback=args.eval_feedback)
    t_eval = time.time() - t_eval
    t_total = time.time() - t_start

    with open(os.path.join(out_dir, 'fd_model.pkl'), 'wb') as f:
        pickle.dump(fd_model, f)
    test_df.to_csv(os.path.join(out_dir, 'test_df.csv'), index=False)
    fd_test_df.to_csv(os.path.join(out_dir, 'fd_test_df.csv'), index=False)
    with open(os.path.join(out_dir, 'res.json'), 'w') as f:
        json.dump(res_dict, f)

    metrics = {
        'dataset': args.dataset,
        'device': str(device),
        'gpu_name': torch.cuda.get_device_name(0) if device.type == 'cuda' else None,
        'torch': torch.__version__,
        'dgl': dgl.__version__,
        'numpy': np.__version__,
        'seed': args.seed,
        'eval_feedback': bool(args.eval_feedback),
        'train_samples_num': len(input_samples),
        'gae_epochs_config': config['model_param']['epochs'],
        'gae_epochs_done': gae_epochs,
        'feedback_epochs_config': config['feedback']['epochs'],
        'feedback_epochs_done': fd_epochs,
        'aug_multiple': config['model_param']['aug_multiple'],
        'res': res_dict,
        'avg5': {
            'naive': float(np.mean(res_dict['naive_res_all'])),
            'fd': float(np.mean(res_dict['fd_res_all'])),
        },
        'timings_sec': {'gae_train': round(t_gae, 2), 'evaluate': round(t_eval, 2), 'total': round(t_total, 2)},
    }
    with open(os.path.join(out_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)
    print('VERIFY_METRICS ' + json.dumps(metrics))
    print('Done. Artifacts in', os.path.abspath(out_dir))


if __name__ == '__main__':
    main()
