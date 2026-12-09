#!/usr/bin/env python3
"""Build data/TAGCora/data.pt: binary bag-of-words features over Text-Attributed Cora.

Input is a dictionary or object with ``raw_text``, ``y`` and ``edge_index``.
"""
import argparse
from pathlib import Path

import torch
from sklearn.feature_extraction.text import CountVectorizer

from tagcora_stopwords import ENGLISH_STOP_WORDS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', default='raw_data/CoraRaw.pt', help='path of the raw dataset')
    parser.add_argument('--out', default='data/TAGCora/data.pt')
    args = parser.parse_args()

    raw = torch.load(args.raw, map_location='cpu', weights_only=False)

    corpus = [
        ' '.join(word for word in text.split() if word not in ENGLISH_STOP_WORDS)
        for text in raw.raw_text
    ]
    features = CountVectorizer(binary=True).fit_transform(corpus).toarray()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        'x': torch.from_numpy(features).to(torch.float32),
        'y': torch.as_tensor(raw.y),
        'edge_index': torch.as_tensor(raw.edge_index),
    }, out)
    print(f'{out}: {features.shape[0]} nodes, {features.shape[1]} features')


if __name__ == '__main__':
    main()
