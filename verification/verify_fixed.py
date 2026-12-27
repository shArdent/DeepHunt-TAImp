#!/usr/bin/env python
"""Unit checks for the 3 minimal bug fixes on branch deephunt-fixed.

Run from the repository root (or anywhere):
    python verification/verify_fixed.py

The script is read-only with respect to res/ and existing result folders.
If data/D1 and data/D2 are not extracted yet, the data zips are extracted to
a temporary directory.
"""
import copy
import json
import os
import pickle
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import dgl
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from models.layers import GraphSAGE  # noqa: E402
from models.rc_scorer import FdModel  # noqa: E402
import models.evaluation as evaluation_mod  # noqa: E402
from models.evaluation import fd_test, evaluation  # noqa: E402


class LegacyUnpickler(pickle.Unpickler):
    """Read data pickles created with DGL 0.9 under DGL 0.9 or 2.x."""

    def find_class(self, module, name):
        if module == 'dgl.heterograph' and name == 'DGLHeteroGraph':
            return dgl.DGLGraph
        return super(LegacyUnpickler, self).find_class(module, name)


def resolve_data_dir():
    env_dir = os.environ.get('DEEPHUNT_DATA_DIR')
    if env_dir:
        p = Path(env_dir)
        if (p / 'D1' / 'cases.csv').exists() and (p / 'D2' / 'cases.csv').exists():
            return p, None
    repo_data = ROOT / 'data'
    if (repo_data / 'D1' / 'cases.csv').exists() and (repo_data / 'D2' / 'cases.csv').exists():
        return repo_data, None
    tmp = Path(tempfile.mkdtemp(prefix='deephunt_verify_data_'))
    for ds in ('D1', 'D2'):
        zip_path = repo_data / ('%s.zip' % ds)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(tmp)
    return tmp, tmp


def load_yaml(ds):
    with open(ROOT / 'config' / ('%s.yaml' % ds), 'r') as f:
        return yaml.safe_load(f)


def build_model(cfg):
    p = cfg['model_param']
    return GraphSAGE(p['in_dim'], p['hidden_dim'], p['out_dim'],
                     p['noise_rate'], p['noise_rate'], p['num_layers'], p['norm'])


def make_dummy_batch(in_dim, num_nodes=8):
    # self-loops included; the point is only to run forward/backward, not realism
    src, dst = [], []
    for i in range(num_nodes):
        src.append(i); dst.append(i)
        src.append(i); dst.append((i + 1) % num_nodes)
        src.append(i); dst.append((i + 2) % num_nodes)
    g = dgl.graph((torch.tensor(src), torch.tensor(dst)), num_nodes=num_nodes)
    x = torch.randn(num_nodes, in_dim)
    return g, x


def check(name, condition, detail=''):
    if not condition:
        raise AssertionError('%s FAILED %s' % (name, detail))
    print('PASS: %s%s' % (name, (' | ' + detail) if detail else ''))


def main():
    print('=' * 78)
    print('DeepHunt deephunt-fixed verification')
    print('repo:', ROOT)
    print('torch:', torch.__version__, '| dgl:', dgl.__version__, '| numpy:', np.__version__)
    data_dir, tmp_dir = resolve_data_dir()
    print('data_dir:', data_dir)
    try:
        cfgs = {'D1': load_yaml('D1'), 'D2': load_yaml('D2')}

        # ------------------------------------------------------------------
        # 1) Parameter registration
        # ------------------------------------------------------------------
        print('\n' + '=' * 78)
        print('[1] Parameter registration')
        expected_params = {'D1': 21026, 'D2': 38570}
        for ds in ('D1', 'D2'):
            model = build_model(cfgs[ds])
            registered = sum(p.numel() for p in model.parameters())
            conv_names = [n for n, _ in model.named_modules() if n.startswith(('encoder.convs.', 'decoder.convs.'))]
            print('%s: registered=%d expected=%d conv_modules=%s' % (ds, registered, expected_params[ds], conv_names))
            check('1.%s all params registered' % ds, registered == expected_params[ds],
                  '%d / %d' % (registered, expected_params[ds]))
            check('1.%s convs are registered submodules' % ds,
                  len([n for n in conv_names if n.endswith('.0')]) >= 2,
                  'found %d conv module entries' % len(conv_names))

        # ------------------------------------------------------------------
        # 2) state_dict keys and weight update after 1 Adam step
        # ------------------------------------------------------------------
        print('\n' + '=' * 78)
        print('[2] state_dict and one-step Adam update')
        torch.manual_seed(42)
        for ds in ('D1', 'D2'):
            model = build_model(cfgs[ds])
            required_keys = [
                'encoder.convs.0.weight', 'encoder.convs.0.bias',
                'decoder.convs.0.weight', 'decoder.convs.0.bias',
            ]
            sd_keys = set(model.state_dict().keys())
            missing = [k for k in required_keys if k not in sd_keys]
            print('%s state_dict keys=%d; required present=%s' % (
                ds, len(sd_keys), [k for k in required_keys if k in sd_keys]))
            check('2.%s convs keys in state_dict' % ds, len(missing) == 0, 'missing=%s' % missing)

            enc_before = model.encoder.convs[0].weight.detach().clone()
            dec_before = model.decoder.convs[0].weight.detach().clone()
            g, x = make_dummy_batch(cfgs[ds]['model_param']['in_dim'])
            opt = torch.optim.Adam(model.parameters(), lr=1e-3)
            opt.zero_grad()
            out = model(g, x)
            loss = nn.MSELoss()(out, x)
            loss.backward()
            enc_grad = None if model.encoder.convs[0].weight.grad is None else float(model.encoder.convs[0].weight.grad.norm())
            dec_grad = None if model.decoder.convs[0].weight.grad is None else float(model.decoder.convs[0].weight.grad.norm())
            opt.step()
            enc_delta = float((model.encoder.convs[0].weight.detach() - enc_before).abs().max())
            dec_delta = float((model.decoder.convs[0].weight.detach() - dec_before).abs().max())
            print('%s encoder.convs[0] grad_norm=%s delta=%.3e | decoder.convs[0] grad_norm=%s delta=%.3e' % (
                ds, enc_grad, enc_delta, dec_grad, dec_delta))
            check('2.%s encoder.convs[0] weight changed' % ds, enc_delta > 0.0, 'delta=%.3e' % enc_delta)
            check('2.%s decoder.convs[0] weight changed' % ds, dec_delta > 0.0, 'delta=%.3e' % dec_delta)

        # ------------------------------------------------------------------
        # 3) Deterministic fd_test (5 identical metric vectors)
        # ------------------------------------------------------------------
        print('\n' + '=' * 78)
        print('[3] Deterministic fd_test')
        ds = 'D2'
        cfg = cfgs[ds]
        node_hash_path = data_dir / ds / 'graphs_info' / 'node_hash.pkl'
        with open(node_hash_path, 'rb') as f:
            node_hash = pickle.load(f)
        cases = pd.read_csv(data_dir / ds / 'cases.csv')
        split_pos = int(len(cases) * cfg['feedback']['sample_num'])
        test_cases = cases.iloc[split_pos:]  # after Fix C: 94 cases for D2
        with open(data_dir / ds / 'samples' / 'test_samples.pkl', 'rb') as f:
            test_samples = LegacyUnpickler(f).load()
        with open(ROOT / 'res' / ds / 'fd_model.pkl', 'rb') as f:
            fd_model = pickle.load(f)
        check('3.checkpoint is FdModel', isinstance(fd_model, FdModel), type(fd_model).__name__)

        vectors = []
        for i in range(5):
            df = fd_test(test_cases, fd_model, test_samples, node_hash, cfg['feedback']['window_size'])
            vec = evaluation(df, 5).tolist()
            vectors.append(tuple(vec))
            print('run %d: %s' % (i + 1, vec))
        unique = set(vectors)
        check('3.fd_test deterministic over 5 runs', len(unique) == 1,
              'unique=%d vector=%s' % (len(unique), vectors[0]))
        check('3.fd_model left in eval mode', fd_model.training is False, 'training=%s' % fd_model.training)

        # ------------------------------------------------------------------
        # 4) Split integrity (D1 63+147, D2 39+94, no dropped index)
        # ------------------------------------------------------------------
        print('\n' + '=' * 78)
        print('[4] Split integrity via patched get_eval_df (stubbed training)')
        expected_splits = {'D1': (63, 147, 210), 'D2': (39, 94, 133)}

        def fake_test(model, samples, node_hash, feat_span):
            return None

        def fake_naive_scorer(cases_arg, samples, loss_df, node_hash, window_size, pre, suc):
            df = cases_arg.copy()
            for k in range(1, 6):
                df['Top%d' % k] = df['cmdb_id'].astype(str) + ':0.0'
            return df

        captured = {}

        def fake_feedback(model, fd_cases, samples, node_hash, cfg_arg):
            captured['feedback_idx'] = list(fd_cases.index)
            return object()

        def fake_fd_test(test_cases_arg, fd_model, samples, node_hash, window_size):
            captured['test_idx'] = list(test_cases_arg.index)
            df = test_cases_arg.copy()
            for k in range(1, 6):
                df['Top%d' % k] = df['cmdb_id'].astype(str) + ':0.0'
            return df

        orig = (evaluation_mod.test, evaluation_mod.naive_scorer,
                evaluation_mod.feedback, evaluation_mod.fd_test)
        evaluation_mod.test = fake_test
        evaluation_mod.naive_scorer = fake_naive_scorer
        evaluation_mod.feedback = fake_feedback
        evaluation_mod.fd_test = fake_fd_test
        try:
            for ds in ('D1', 'D2'):
                cfg = copy.deepcopy(cfgs[ds])
                cfg['path']['case_dir'] = str(data_dir / ds / 'cases.csv')
                cfg['path']['graph_dir'] = str(data_dir / ds / 'graphs_info')
                cfg['path']['sample_dir'] = str(data_dir / ds / 'samples')
                cases_ds = pd.read_csv(cfg['path']['case_dir'])
                captured.clear()
                evaluation_mod.get_eval_df(None, cases_ds, None, cfg)
                fd_idx = captured.get('feedback_idx', [])
                te_idx = captured.get('test_idx', [])
                exp_fd, exp_te, exp_tot = expected_splits[ds]
                all_idx = list(cases_ds.index)
                print('%s: feedback=%d test=%d total=%d (expected %d+%d=%d)' % (
                    ds, len(fd_idx), len(te_idx), len(fd_idx) + len(te_idx), exp_fd, exp_te, exp_tot))
                check('4.%s split sizes' % ds,
                      len(fd_idx) == exp_fd and len(te_idx) == exp_te,
                      'got %d/%d expected %d/%d' % (len(fd_idx), len(te_idx), exp_fd, exp_te))
                check('4.%s no dropped/duplicated cases' % ds,
                      len(fd_idx) + len(te_idx) == exp_tot and
                      len(set(fd_idx)) == len(fd_idx) and len(set(te_idx)) == len(te_idx) and
                      set(fd_idx).isdisjoint(set(te_idx)) and set(fd_idx) | set(te_idx) == set(all_idx),
                      'sum=%d/%d unique=%d disjoint=%s' % (
                          len(fd_idx) + len(te_idx), exp_tot, len(set(fd_idx) | set(te_idx)),
                          set(fd_idx).isdisjoint(set(te_idx))))
        finally:
            (evaluation_mod.test, evaluation_mod.naive_scorer,
             evaluation_mod.feedback, evaluation_mod.fd_test) = orig

        print('\n' + '=' * 78)
        print('ALL 4 CHECKS PASSED')
    finally:
        if tmp_dir is not None and tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == '__main__':
    main()
