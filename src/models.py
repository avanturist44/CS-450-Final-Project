import torch.nn as nn


class ECGEncoder(nn.Module):
    def __init__(self, in_leads=12, embed_dim=256):
        super().__init__()
        raise NotImplementedError

    def forward(self, x):
        raise NotImplementedError


class ECGClassifier(nn.Module):
    # text_dim=None gives the plain baseline, anything else adds the projection layers
    def __init__(self, n_classes, embed_dim=256, proj_dim=128, text_dim=None):
        super().__init__()
        raise NotImplementedError

    def forward(self, x, text_emb=None):
        raise NotImplementedError
