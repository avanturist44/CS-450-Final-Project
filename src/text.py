import re

import numpy as np
from sentence_transformers import SentenceTransformer

NO_CONTENT = {"", "trace only requested"}


def clean_report(text):
    text = text.lower() if isinstance(text, str) else ""
    # drop the annotator's edit notes and the ECG machine's sign-off line
    text = text.split("edit:")[0]
    text = text.replace("unbestätigter bericht", " ").replace("4.46", " ")
    text = re.sub(r"[.,;:]+(\s|$)", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return "" if text in NO_CONTENT else text


def index_reports(reports):
    cleaned = [clean_report(r) for r in reports]
    unique = sorted(set(cleaned) - {""})
    lookup = {text: i for i, text in enumerate(unique)}
    report_ids = np.array([lookup.get(text, -1) for text in cleaned])
    return unique, report_ids


def embed_reports(texts, encoder_name, batch_size, device):
    encoder = SentenceTransformer(encoder_name, device=str(device))
    emb = encoder.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    return emb.astype(np.float32)
