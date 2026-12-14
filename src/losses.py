import torch
import torch.nn.functional as F


def contrastive_loss(ecg_z, text_z, report_ids, temperature):
    keep = report_ids >= 0
    ecg_z = F.normalize(ecg_z[keep], dim=1)
    text_z = F.normalize(text_z[keep], dim=1)
    ids = report_ids[keep]
    if len(ids) < 2:
        return ecg_z.sum() * 0.0

    logits = ecg_z @ text_z.T / temperature

    # another ECG with the exact same report text is not a real mismatch, so leave it out
    same_text = ids[:, None] == ids[None, :]
    own_pair = torch.eye(len(ids), dtype=torch.bool, device=logits.device)
    logits = logits.masked_fill(same_text & ~own_pair, float("-inf"))

    targets = torch.arange(len(ids), device=logits.device)
    return (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets)) / 2
