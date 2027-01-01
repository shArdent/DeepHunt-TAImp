#!/usr/bin/env python
"""Unit checks for Experiment B: per-instance masking and decoupled dropout.

Run from the repository root (or anywhere):
    python verification/verify_exp_b.py

The script uses temporary tensors and reads configs only; it does not touch
res/, res_colab_fixed/, res_colab_exp_a/, or res_colab_exp_b/.
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.layers import GraphSAGE  # noqa: E402
from models.noise_engineering import (  # noqa: E402
    apply_masking,
    data_aug,
    masked_fraction,
    per_instance_feature_mask,
)
from models.train import resolve_training_config  # noqa: E402


class DummyGraph(object):
    def __init__(self, num_nodes):
        self.num_nodes = num_nodes

    def number_of_nodes(self):
        return self.num_nodes


def reset_rng(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)


def measure_mask(shape, mask_rate, mode, trials=30, seed=123):
    reset_rng(seed)
    graph = DummyGraph(shape[0])
    total_elements = 0
    zero_elements = 0
    total_rows = 0
    zero_rows = 0
    total_cols = 0
    zero_cols = 0
    for _ in range(trials):
        feats = torch.ones(shape)
        if mode == 'per_instance':
            masked = per_instance_feature_mask(feats, mask_rate)
        else:
            _, masked = data_aug(graph, feats, mask_rate)
        is_zero = masked == 0
        total_elements += masked.numel()
        zero_elements += int(is_zero.sum().item())
        total_rows += shape[0]
        zero_rows += int(is_zero.all(dim=1).sum().item())
        total_cols += shape[1]
        zero_cols += int(is_zero.all(dim=0).sum().item())
    return {
        'masked_fraction': zero_elements / float(total_elements),
        'zero_row_fraction': zero_rows / float(total_rows),
        'zero_col_fraction': zero_cols / float(total_cols),
    }


def check_masking_rate():
    details = []
    shapes = {'D1': (46, 130), 'D2': (18, 266)}
    for dataset, shape in shapes.items():
        per_instance = measure_mask(shape, 0.3, 'per_instance', seed=101)
        legacy = measure_mask(shape, 0.3, 'legacy', seed=202)
        assert 0.28 <= per_instance['masked_fraction'] <= 0.32, (
            '%s per-instance fraction %.4f outside 0.30 +/- 0.02'
            % (dataset, per_instance['masked_fraction'])
        )
        assert per_instance['zero_row_fraction'] < 0.005, (
            '%s per-instance zero-row fraction %.4f too high'
            % (dataset, per_instance['zero_row_fraction'])
        )
        assert per_instance['zero_col_fraction'] < 0.005, (
            '%s per-instance zero-column fraction %.4f too high'
            % (dataset, per_instance['zero_col_fraction'])
        )
        assert 0.45 <= legacy['masked_fraction'] <= 0.56, (
            '%s legacy fraction %.4f is not near the expected ~0.51'
            % (dataset, legacy['masked_fraction'])
        )
        details.append(
            '%s per_instance=%.4f zero_rows=%.4f zero_cols=%.4f '
            'legacy=%.4f'
            % (
                dataset,
                per_instance['masked_fraction'],
                per_instance['zero_row_fraction'],
                per_instance['zero_col_fraction'],
                legacy['masked_fraction'],
            )
        )
    return '; '.join(details)


def check_legacy_backward_compatibility():
    details = []
    cases = {'D1': (46, 130), 'D2': (18, 266)}
    for dataset, shape in cases.items():
        graph = DummyGraph(shape[0])
        torch.manual_seed(303)
        feats = torch.randn(shape)
        reset_rng(404)
        _, original = data_aug(graph, feats, 0.3)
        reset_rng(404)
        _, selected = apply_masking(
            graph, feats, 0.3, 'batch_legacy'
        )
        assert torch.equal(original, selected), (
            '%s: batch_legacy selector differs from original data_aug' % dataset
        )
        reset_rng(505)
        direct = per_instance_feature_mask(feats, 0.3)
        reset_rng(505)
        _, through_selector = apply_masking(
            graph, feats, 0.3, 'per_instance'
        )
        assert torch.equal(direct, through_selector), (
            '%s: per_instance selector differs from direct masking' % dataset
        )
        details.append('%s legacy_bitwise_equal=True' % dataset)
    return '; '.join(details)


def check_zero_rate():
    torch.manual_seed(606)
    feats = torch.randn(46, 130)
    output = per_instance_feature_mask(feats, 0.0)
    assert output is feats, 'mask_rate=0 should return the input object unchanged'
    assert torch.equal(output, feats), 'mask_rate=0 changed the input tensor'
    assert masked_fraction(feats, output) == 0.0
    return 'mask_rate=0 returns the same object and bitwise-equal tensor'


def check_decoupled_dropout_and_mask():
    legacy = resolve_training_config({'noise_rate': 0.3})
    assert legacy == {
        'mask_mode': 'batch_legacy',
        'mask_rate': 0.3,
        'dropout': 0.3,
        'loss_type': 'modal',
    }, 'legacy fallback changed: %r' % (legacy,)

    left = resolve_training_config({
        'noise_rate': 0.3,
        'mask_mode': 'per_instance',
        'mask_rate': 0.2,
        'dropout': 0.1,
    })
    right = resolve_training_config({
        'noise_rate': 0.3,
        'mask_mode': 'per_instance',
        'mask_rate': 0.5,
        'dropout': 0.2,
    })
    model_left = GraphSAGE(
        10, 8, 4, left['dropout'], left['mask_rate'], 2, 'none'
    )
    model_right = GraphSAGE(
        10, 8, 4, right['dropout'], right['mask_rate'], 2, 'none'
    )
    assert model_left.encoder.dropout.p == 0.1
    assert model_left.decoder.dropout.p == 0.1
    assert model_right.encoder.dropout.p == 0.2
    assert model_right.decoder.dropout.p == 0.2
    assert model_left.mask_rate == 0.2
    assert model_right.mask_rate == 0.5
    assert (
        resolve_training_config({
            'noise_rate': 0.3,
            'mask_mode': 'per_instance',
            'mask_rate': 0.5,
            'dropout': 0.1,
        })['dropout']
        == 0.1
    ), 'changing mask_rate must not change dropout'
    assert (
        resolve_training_config({
            'noise_rate': 0.3,
            'mask_mode': 'per_instance',
            'mask_rate': 0.2,
            'dropout': 0.9,
        })['mask_rate']
        == 0.2
    ), 'changing dropout must not change mask_rate'
    return (
        'legacy_fallback=(dropout=0.3,mask=0.3); '
        'dropout=[0.1,0.2]; mask_rate=[0.2,0.5]'
    )


def sha256_file(path):
    # Git may check text files out with CRLF on Windows; hash logical LF content.
    return hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def check_config_isolation():
    expected_hashes = {
        'D1.yaml': 'cce0f285703996d3ecb2406c6c0287a63625c5612e4c27fc89bbc94a046064ce',
        'D2.yaml': 'c78bd574cf7294acfe3b5c379820c986cd90e36a73f39ff9bd8fbe5ab3ec25e6',
    }
    for filename, expected_hash in expected_hashes.items():
        actual_hash = sha256_file(ROOT / 'config' / filename)
        assert actual_hash == expected_hash, (
            '%s changed: %s != %s' % (filename, actual_hash, expected_hash)
        )

    details = []
    for dataset in ('D1', 'D2'):
        with open(ROOT / 'config' / ('%s.yaml' % dataset), 'r') as handle:
            base = yaml.safe_load(handle)['model_param']
        base_resolved = resolve_training_config(base)
        assert base_resolved['mask_mode'] == 'batch_legacy'
        assert base_resolved['mask_rate'] == base['noise_rate']
        assert base_resolved['dropout'] == base['noise_rate']
        assert base_resolved['loss_type'] == 'modal'

        with open(
            ROOT / 'config' / ('%s_exp_b.yaml' % dataset), 'r'
        ) as handle:
            exp_b = yaml.safe_load(handle)['model_param']
        exp_b_resolved = resolve_training_config(exp_b)
        assert exp_b_resolved == {
            'mask_mode': 'per_instance',
            'mask_rate': 0.3,
            'dropout': 0.1,
            'loss_type': 'modal',
        }, '%s_exp_b resolved to %r' % (dataset, exp_b_resolved)
        details.append(
            '%s base=legacy/%s exp_b=per_instance/0.3/dropout0.1/loss_modal'
            % (dataset, base['noise_rate'])
        )
    return 'baseline hashes unchanged; ' + '; '.join(details)


def main():
    print('=== Experiment B: per-instance masking verification ===')
    checks = [
        ('Masking rate accuracy and zero row/column rate', check_masking_rate),
        ('Legacy batch masking backward compatibility', check_legacy_backward_compatibility),
        ('mask_rate=0 is a no-op', check_zero_rate),
        ('Dropout and mask_rate are decoupled', check_decoupled_dropout_and_mask),
        ('Config isolation and modal loss default', check_config_isolation),
    ]
    failed = False
    for index, (label, check) in enumerate(checks, start=1):
        try:
            detail = check()
        except Exception as exc:  # noqa: BLE001
            failed = True
            print('[%d/5] FAIL - %s: %s' % (index, label, exc))
        else:
            print('[%d/5] PASS - %s: %s' % (index, label, detail))
    if failed:
        print('Experiment B verification FAILED.')
        return 1
    print('All 5 checks PASS.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
