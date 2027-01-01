#!/usr/bin/env python
"""Unit checks for Experiment A: AdaptiveModalLoss uncertainty weighting.

Run from the repository root (or anywhere):
    python verification/verify_exp_a.py

This script only uses configs and temporary tensors; it does not read or
write res/, res_colab_fixed/, or any existing result artifact.
"""
import math
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.layers import AdaptiveModalLoss, ModalLoss  # noqa: E402
from models.train import _is_loss_improvement  # noqa: E402

EXPECTED_SPANS = {'D1': 4, 'D2': 3}


def load_config(dataset):
    with open(ROOT / 'config' / f'{dataset}.yaml', 'r') as handle:
        return yaml.load(handle, Loader=yaml.FullLoader)


def load_batch(dataset, seed=0):
    config = load_config(dataset)
    model_config = config['model_param']
    torch.manual_seed(seed)
    inputs = torch.randn(16, model_config['in_dim'])
    targets = torch.randn(16, model_config['in_dim'])
    return model_config['feat_span'], inputs, targets


def check_initial_equivalence():
    details = []
    for dataset in ('D1', 'D2'):
        spans, inputs, targets = load_batch(dataset)
        adaptive = AdaptiveModalLoss(spans)
        baseline = ModalLoss(spans)
        assert torch.equal(adaptive.log_vars.detach(), torch.zeros(len(spans)))
        with torch.no_grad():
            weighted = adaptive(inputs, targets)
            # Exclude the +s_m terms. They are exactly zero at initialization.
            unweighted_part = weighted - adaptive.log_vars.sum()
            raw = baseline(inputs, targets)
        diff = abs(unweighted_part.item() - raw.item())
        assert diff < 1e-6, f'{dataset}: difference {diff} >= 1e-6'
        details.append(f'{dataset} max_abs_diff={diff:.3e}')
    return '; '.join(details)


def check_parameter_counts():
    details = []
    for dataset, expected in EXPECTED_SPANS.items():
        spans, _, _ = load_batch(dataset)
        adaptive = AdaptiveModalLoss(spans)
        params = list(adaptive.parameters())
        count = sum(param.numel() for param in params)
        assert len(params) == 1, f'{dataset}: expected one parameter tensor'
        assert count == expected, f'{dataset}: expected {expected}, got {count}'
        details.append(f'{dataset} params={count}')
    return '; '.join(details)


def check_adam_step():
    details = []
    for dataset, expected in EXPECTED_SPANS.items():
        spans, inputs, targets = load_batch(dataset, seed=7)
        adaptive = AdaptiveModalLoss(spans)
        optimizer = torch.optim.Adam(adaptive.parameters(), lr=1e-3)
        before = adaptive.log_vars.detach().clone()
        optimizer.zero_grad()
        loss = adaptive(inputs, targets)
        loss.backward()
        optimizer.step()
        after = adaptive.log_vars.detach()
        max_delta = (after - before).abs().max().item()
        assert max_delta > 0.0, f'{dataset}: log_vars did not change'
        assert torch.isfinite(after).all(), f'{dataset}: non-finite log_vars'
        assert ((after >= -3.0) & (after <= 3.0)).all(), (
            f'{dataset}: log_vars outside [-3, 3]: {after.tolist()}'
        )
        details.append(
            f'{dataset} params={expected} max_delta={max_delta:.3e} '
            f'log_vars={[round(v, 6) for v in after.tolist()]}'
        )
    return '; '.join(details)


def check_negative_adaptive_early_stopping():
    spans, inputs, targets = load_batch('D2', seed=11)
    adaptive = AdaptiveModalLoss(spans)
    baseline = ModalLoss(spans)
    with torch.no_grad():
        # Low reconstruction error with s_m clamped to -3 can make the
        # adaptive objective negative, while raw MSE remains non-negative.
        adaptive.log_vars.fill_(-3.0)
        targets = inputs + 1e-3 * torch.randn_like(inputs)
        adaptive_loss = adaptive(inputs, targets).item()
        raw_loss = baseline(inputs, targets).item()

    assert raw_loss > 0.0, 'expected a positive raw reconstruction loss'
    assert adaptive_loss < 0.0, (
        f'expected a negative adaptive loss, got {adaptive_loss}'
    )
    prev_raw_loss = 0.01
    assert _is_loss_improvement(prev_raw_loss, raw_loss, 1e-3), (
        'raw loss should count as improvement even when adaptive loss is negative'
    )
    assert not _is_loss_improvement(0.01, 0.0099, 1e-3), (
        'early-stopping threshold comparison changed from the baseline'
    )
    return (
        f'adaptive_loss={adaptive_loss:.6f} raw_modal_loss={raw_loss:.6e} '
        f'improvement_on_raw={_is_loss_improvement(prev_raw_loss, raw_loss, 1e-3)}'
    )


def check_get_weights():
    details = []
    assignments = {
        'D1': [-4.0, -0.5, 0.5, 4.0],
        'D2': [-4.0, 0.0, 4.0],
    }
    for dataset, expected in EXPECTED_SPANS.items():
        spans, _, _ = load_batch(dataset)
        adaptive = AdaptiveModalLoss(spans)
        with torch.no_grad():
            adaptive.log_vars.copy_(torch.tensor(assignments[dataset]))
        weights = adaptive.get_weights()
        assert len(weights) == expected, (
            f'{dataset}: expected {expected} weights, got {len(weights)}'
        )
        assert all(isinstance(weight, float) for weight in weights), (
            f'{dataset}: weights must be Python floats'
        )
        assert all(math.isfinite(weight) and weight > 0.0 for weight in weights), (
            f'{dataset}: weights must be positive and finite'
        )
        clamped = [-3.0 if value < -3.0 else 3.0 if value > 3.0 else value
                   for value in assignments[dataset]]
        expected_weights = [math.exp(-value) for value in clamped]
        assert all(
            math.isclose(weight, expected_weight, rel_tol=1e-12, abs_tol=1e-12)
            for weight, expected_weight in zip(weights, expected_weights)
        ), f'{dataset}: get_weights did not apply clamp correctly'
        details.append(f'{dataset} weights={[round(w, 6) for w in weights]}')
    return '; '.join(details)


def main():
    print('=== Experiment A: AdaptiveModalLoss verification ===')
    checks = [
        ('Initialization matches ModalLoss', check_initial_equivalence),
        ('Exact parameter counts (D1=4, D2=3)', check_parameter_counts),
        ('One Adam step changes bounded log_vars', check_adam_step),
        ('Early stopping remains based on raw loss', check_negative_adaptive_early_stopping),
        ('get_weights returns positive finite floats', check_get_weights),
    ]
    failed = False
    for index, (label, check) in enumerate(checks, start=1):
        try:
            detail = check()
        except Exception as exc:  # noqa: BLE001
            failed = True
            print(f'[{index}/5] FAIL - {label}: {exc}')
        else:
            print(f'[{index}/5] PASS - {label}: {detail}')
    if failed:
        print('Experiment A verification FAILED.')
        return 1
    print('All 5 checks PASS.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
