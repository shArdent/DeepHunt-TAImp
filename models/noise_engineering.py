import torch
import numpy as np

def data_aug(g, features, mask_rate):
    # Randomly mask a certain number of vertices.
    mask = torch.rand(g.number_of_nodes()) < mask_rate
    # Randomly mask a certain number of feature dimensions.
    z = features * torch.from_numpy(np.random.choice([0, 1], size=features.shape[-1], p=[mask_rate, 1-mask_rate])).float()
    z = torch.where(mask.unsqueeze(-1), torch.zeros_like(z), z)
    return g, z


def per_instance_feature_mask(feats, mask_rate):
    """Zero each (node, feature) element independently with probability mask_rate.

    The mask has the same shape, device, and dtype as ``feats``. Masked entries
    are set strictly to zero without rescaling the kept entries.
    """
    if mask_rate <= 0:
        return feats
    if mask_rate >= 1:
        return torch.zeros_like(feats)
    mask = (
        torch.rand(feats.shape, device=feats.device, dtype=feats.dtype) >= mask_rate
    ).to(dtype=feats.dtype)
    return feats * mask


def masked_fraction(feats, masked_feats):
    """Fraction of originally non-zero elements set to zero by a mask."""
    with torch.no_grad():
        nonzero = feats != 0
        count = nonzero.sum().item()
        if count == 0:
            return 0.0
        introduced = nonzero & (masked_feats == 0)
        return float(introduced.sum().item()) / float(count)


def apply_masking(g, features, mask_rate, mask_mode='batch_legacy'):
    """Select legacy batch masking or per-instance element-wise masking."""
    if mask_mode == 'per_instance':
        return g, per_instance_feature_mask(features, mask_rate)
    if mask_mode == 'batch_legacy':
        return data_aug(g, features, mask_rate)
    raise ValueError('invalid mask_mode: %r' % (mask_mode,))
