import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, c_in, c_out, stride, kernel=7):
        super().__init__()
        pad = kernel // 2
        self.conv1 = nn.Conv1d(c_in, c_out, kernel, stride, pad, bias=False)
        self.bn1 = nn.BatchNorm1d(c_out)
        self.conv2 = nn.Conv1d(c_out, c_out, kernel, 1, pad, bias=False)
        self.bn2 = nn.BatchNorm1d(c_out)
        self.skip = None
        if stride != 1 or c_in != c_out:
            self.skip = nn.Sequential(
                nn.Conv1d(c_in, c_out, 1, stride, bias=False),
                nn.BatchNorm1d(c_out),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + (x if self.skip is None else self.skip(x)))


class ECGEncoder(nn.Module):
    def __init__(self, in_leads=12, embed_dim=256):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_leads, 64, 15, 2, 7, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(),
        )
        self.blocks = nn.Sequential(
            ResBlock(64, 64, 1),
            ResBlock(64, 128, 2),
            ResBlock(128, 256, 2),
            ResBlock(256, embed_dim, 2),
        )

    def forward(self, x):
        return self.blocks(self.stem(x)).mean(dim=2)


class ECGClassifier(nn.Module):
    # text_dim=None gives the plain baseline, anything else adds the projection layers
    def __init__(self, n_classes, embed_dim=256, proj_dim=128, text_dim=None, dropout=0.3):
        super().__init__()
        self.encoder = ECGEncoder(embed_dim=embed_dim)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(embed_dim, n_classes)
        self.ecg_proj = None
        self.text_proj = None
        if text_dim is not None:
            # put the random state back afterwards so both models start from the
            # same encoder weights and then see the same batches in the same order
            state = torch.get_rng_state()
            self.ecg_proj = nn.Linear(embed_dim, proj_dim)
            self.text_proj = nn.Linear(text_dim, proj_dim)
            torch.set_rng_state(state)

    def forward(self, x, text_emb=None):
        h = self.encoder(x)
        logits = self.head(self.drop(h))
        if text_emb is None:
            return logits
        return logits, self.ecg_proj(h), self.text_proj(text_emb)


@torch.no_grad()
def predict(model, signals, mean, std, device, batch_size=256):
    model.eval()
    probs = []
    for i in range(0, len(signals), batch_size):
        x = (np.asarray(signals[i:i + batch_size]) - mean) / std
        logits = model(torch.from_numpy(x).to(device))
        probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probs)
