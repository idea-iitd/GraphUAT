"""Attribution settings: ``configs/attribution.yaml``, then the dataset file's ``attribution`` block."""
from dataclasses import fields
from typing import Any, Type, TypeVar

import yaml

from graphuat.runs import CONFIG_DIR

T = TypeVar('T')


def load_block(cls: Type[T], block: str, dataset: str, **overrides: Any) -> T:
    """``attribution.yaml``'s ``block``, then ``attribution.<block>`` of the dataset file, then ``overrides``.

    Overrides that are ``None`` are ignored, so CLI defaults can be passed through unchanged.
    """
    with open(CONFIG_DIR / 'attribution.yaml', 'r', encoding='utf-8') as f:
        values = dict(yaml.safe_load(f)[block])
    with open(CONFIG_DIR / 'datasets' / f'{dataset}.yaml', 'r', encoding='utf-8') as f:
        values.update(((yaml.safe_load(f) or {}).get('attribution') or {}).get(block) or {})
    values.update({key: value for key, value in overrides.items() if value is not None})

    known = {field.name for field in fields(cls)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f'unknown {block} attribution settings: {sorted(unknown)}')
    return cls(**values)
