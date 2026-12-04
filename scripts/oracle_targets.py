"""Resolve frozen oracle views without collapsing duplicate protein IDs."""
from pathlib import Path


def frozen_row(rows, target):
    matches = [r for r in rows if Path(r['path']).name == target['file']
               and r['record_id'] == target['record_id']]
    if len(matches) != 1:
        raise ValueError('Expected one exact frozen view: ' + target['file'])
    return matches[0]
