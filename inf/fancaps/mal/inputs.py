"""The Fancaps side: shows with their episodes, and how many screenshots each episode has.

Both come from the published index ``deepghs/fancaps_index``: ``bangumi.json`` lists the shows with their
episodes in natural title order, and ``fancaps.parquet`` has one row per screenshot. Only the ``episode_id``
column of the latter is read, through range requests: a few hundred kilobytes instead of the whole table.
"""
import hashlib
import json
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import pyarrow.parquet as pq
from ditk import logging
from hfutils.operate import get_hf_client, get_hf_fs

from inf.utils.safe import safe_hf_hub_download


def load_shows(source_repo: str, cache_dir: str) -> Tuple[List[dict], str]:
    """``(shows, revision)``: every bangumi with ``id``, ``title``, ``url`` and ``episodes`` (each with ``id``,
    ``title``, ``url``), and the commit of the index they were read from."""
    client = get_hf_client()
    revision = client.dataset_info(source_repo).sha
    path = safe_hf_hub_download(client, source_repo, 'bangumi.json', repo_type='dataset', revision=revision,
                                local_dir=cache_dir)
    with open(path, 'r') as f:
        shows = json.load(f)
    shows = [s for s in shows if s.get('episodes')]
    return sorted(shows, key=lambda s: s['id']), revision


def load_episode_counts(source_repo: str, revision: str, attempts: int = 3) -> Dict[int, int]:
    """Screenshots per ``episode_id``, counted from the ``episode_id`` column alone."""
    last = None
    for attempt in range(1, attempts + 1):
        try:
            started = time.time()
            fs = get_hf_fs()
            counts: Dict[int, int] = {}
            with fs.open(f'datasets/{source_repo}@{revision}/fancaps.parquet', 'rb') as f:
                pf = pq.ParquetFile(f)
                for i in range(pf.num_row_groups):
                    column = pf.read_row_group(i, columns=['episode_id']).column(0).to_numpy()
                    ids, n = np.unique(column, return_counts=True)
                    for episode_id, count in zip(ids.tolist(), n.tolist()):
                        counts[episode_id] = counts.get(episode_id, 0) + count
            logging.info(f'Counted screenshots of {len(counts):,} episodes in {time.time() - started:.0f}s.')
            return counts
        except Exception as err:  # network errors of every kind are retried the same way
            last = err
            logging.warning(f'Counting screenshots failed ({attempt}/{attempts}): {err!r}')
            time.sleep(10 * attempt)
    raise RuntimeError(f'could not read the screenshot counts: {last!r}')


def load_counts_file(path: str) -> Dict[int, int]:
    """Counts from a ``{episode_id: count}`` json file, for smoke runs that must not touch the big table."""
    with open(path, 'r') as f:
        return {int(k): int(v) for k, v in json.load(f).items()}


def attach_shots(shows: List[dict], counts: Dict[int, int]) -> List[dict]:
    """Give every show a ``shots`` list aligned with its episodes (None where an episode has no screenshot)."""
    for show in shows:
        show['shots'] = [counts.get(ep['id']) or None for ep in show['episodes']]
    return shows


def input_hash(show: dict) -> str:
    """Fingerprint of everything the matching reads from Fancaps. A show whose fingerprint changed is
    matched again; one whose fingerprint is the same is not, unless the last verdict has expired."""
    payload = json.dumps([show['title'], show['url'], [[e['id'], e['title'], e['url']] for e in show['episodes']],
                          show['shots']], ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha1(payload.encode('utf-8')).hexdigest()


def cache_dir_for(work: str) -> str:
    path = os.path.join(work, 'source')
    os.makedirs(path, exist_ok=True)
    return path
