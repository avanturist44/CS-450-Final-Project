from torch.utils.data import Dataset


def load_metadata(root):
    raise NotImplementedError


def build_labels(meta, root, classes):
    raise NotImplementedError


def load_signals(meta, root, sampling_rate):
    raise NotImplementedError


def split_indices(meta, train_folds, val_fold, test_fold):
    raise NotImplementedError


def fit_normalizer(train_signals):
    raise NotImplementedError


class ECGDataset(Dataset):
    def __init__(self, signals, labels, text_emb=None, report_ids=None):
        raise NotImplementedError

    def __len__(self):
        raise NotImplementedError

    def __getitem__(self, idx):
        raise NotImplementedError
