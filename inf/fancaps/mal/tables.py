"""The published tables and the in-memory store that produces them.

``bangumi.parquet``       one row per Fancaps show
``episodes.parquet``      one row per Fancaps episode, with its MAL ``(anime_id, episode_id)`` pairs
``mal_anime.parquet``     the MAL entries those rows point to, with the path of the downloaded cover
``mal_episodes.parquet``  the episodes of those entries (titles and air dates for the human-readable pages)

The store is the only thing a commit is built from, and :meth:`Store.tables` prunes it to exactly what is
referenced, so the published tables never carry an entry nobody points to.
"""
import json
import os
from typing import Dict, Iterable, List, Optional

import pyarrow as pa
import pyarrow.parquet as pq

PIPELINE_VERSION = 1

BANGUMI_SCHEMA = pa.schema([
    ('fancaps_bangumi_id', pa.int64()),
    ('fancaps_title', pa.string()),
    ('fancaps_url', pa.string()),
    ('fancaps_episode_count', pa.int32()),
    ('fancaps_image_count', pa.int64()),
    ('fancaps_latest_episode_id', pa.int64()),
    ('status', pa.string()),
    ('method', pa.string()),
    ('mal_ids', pa.list_(pa.int64())),
    ('candidate_mal_ids', pa.list_(pa.int64())),
    ('exact_episodes', pa.int32()),
    ('unresolved_episodes', pa.int32()),
    ('not_on_mal_episodes', pa.int32()),
    ('note', pa.string()),
    ('input_hash', pa.string()),
    ('pipeline_version', pa.int32()),
    ('checked_at', pa.string()),
])

EPISODE_SCHEMA = pa.schema([
    ('fancaps_episode_id', pa.int64()),
    ('fancaps_bangumi_id', pa.int64()),
    ('position', pa.int32()),
    ('fancaps_title', pa.string()),
    ('fancaps_url', pa.string()),
    ('image_count', pa.int32()),
    ('status', pa.string()),
    ('mal_pairs', pa.list_(pa.struct([('anime_id', pa.int64()), ('episode_id', pa.int64())]))),
    ('evidence', pa.string()),
    ('note', pa.string()),
])

MAL_ANIME_SCHEMA = pa.schema([
    ('mal_id', pa.int64()),
    ('mal_url', pa.string()),
    ('title', pa.string()),
    ('title_english', pa.string()),
    ('title_japanese', pa.string()),
    ('type', pa.string()),
    ('episodes', pa.int32()),
    ('status', pa.string()),
    ('aired_from', pa.string()),
    ('aired_to', pa.string()),
    ('year', pa.int32()),
    ('season', pa.string()),
    ('duration_sec', pa.int32()),
    ('studios', pa.list_(pa.struct([('studio_id', pa.int64()), ('name', pa.string()), ('url', pa.string())]))),
    ('cover_path', pa.string()),
    ('cover_sha256', pa.string()),
    ('cover_source_url', pa.string()),
    ('fetched_at', pa.string()),
])

MAL_EPISODE_SCHEMA = pa.schema([
    ('mal_anime_id', pa.int64()),
    ('mal_episode_id', pa.int32()),
    ('title', pa.string()),
    ('title_japanese', pa.string()),
    ('aired', pa.string()),
    ('duration_sec', pa.int32()),
    ('recap', pa.bool_()),
    ('filler', pa.bool_()),
    ('url', pa.string()),
])

SCHEMAS = {
    'bangumi': BANGUMI_SCHEMA,
    'episodes': EPISODE_SCHEMA,
    'mal_anime': MAL_ANIME_SCHEMA,
    'mal_episodes': MAL_EPISODE_SCHEMA,
}
FILES = {name: f'{name}.parquet' for name in SCHEMAS}

STATUS_ORDER = ('exact', 'partial', 'unresolved', 'not_on_mal')
EPISODE_STATUSES = ('exact', 'unresolved', 'not_on_mal')
EVIDENCE = ('title', 'label', 'duration', 'consensus')


def show_status(episode_statuses: Iterable[str]) -> str:
    """A show's status from the statuses of its episodes."""
    states = set(episode_statuses)
    if states == {'exact'}:
        return 'exact'
    if states == {'not_on_mal'}:
        return 'not_on_mal'
    if 'exact' not in states and 'not_on_mal' not in states:
        return 'unresolved'
    return 'partial'


def cover_path(mal_id: int) -> str:
    """Where the cover of a MAL entry lives in the repository (sharded to keep directories small)."""
    return f'covers/{mal_id // 1000:03d}/{mal_id}.jpg'


class Tables:
    """The four tables as lists of plain dicts, sorted the way they are published."""

    def __init__(self, bangumi: List[dict], episodes: List[dict], mal_anime: List[dict],
                 mal_episodes: List[dict]):
        self.bangumi = bangumi
        self.episodes = episodes
        self.mal_anime = mal_anime
        self.mal_episodes = mal_episodes

    def as_dict(self) -> Dict[str, List[dict]]:
        return dict(bangumi=self.bangumi, episodes=self.episodes, mal_anime=self.mal_anime,
                    mal_episodes=self.mal_episodes)

    def write(self, directory: str) -> Dict[str, str]:
        """Write the four parquet files; returns ``{table name: path}``."""
        paths = {}
        for name, rows in self.as_dict().items():
            path = os.path.join(directory, FILES[name])
            pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMAS[name]), path, compression='zstd')
            paths[name] = path
        return paths

    @classmethod
    def read(cls, directory: str) -> 'Tables':
        loaded = {}
        for name, schema in SCHEMAS.items():
            loaded[name] = conform(pq.read_table(os.path.join(directory, FILES[name])), schema, FILES[name]).to_pylist()
        return cls(**loaded)

    @classmethod
    def empty(cls) -> 'Tables':
        return cls([], [], [], [])


def conform(table: pa.Table, schema: pa.Schema, name: str) -> pa.Table:
    """``table`` in the shape of ``schema``. A column the table lacks is read as null, so a commit written before
    the column existed can still be read and resumed from; a column this code does not know is an error, it
    would be lost on the next write."""
    unknown = [c for c in table.column_names if c not in schema.names]
    if unknown:
        raise ValueError(f'{name} has columns this version does not know: {unknown}')
    columns = []
    for field in schema:
        if field.name in table.column_names:
            column = table[field.name]
            columns.append(column if column.type == field.type else column.cast(field.type))
        else:
            columns.append(pa.nulls(table.num_rows, field.type))
    return pa.Table.from_arrays(columns, schema=schema)


def _pairs(pairs: Optional[List[list]]) -> List[dict]:
    return [dict(anime_id=int(a), episode_id=None if k is None else int(k)) for a, k in pairs or []]


def bangumi_row(show: dict, outcome: dict, input_hash: str, checked_at: str, pipeline_version: int) -> dict:
    episodes = outcome['episodes'].values()
    count = lambda status: sum(1 for e in episodes if e['status'] == status)  # noqa: E731
    return dict(
        fancaps_bangumi_id=show['id'], fancaps_title=show['title'], fancaps_url=show['url'],
        fancaps_episode_count=len(show['episodes']), fancaps_image_count=sum(c or 0 for c in show['shots']),
        fancaps_latest_episode_id=max(e['id'] for e in show['episodes']), status=outcome['status'],
        method=outcome['method'], mal_ids=list(outcome['mal_ids']),
        candidate_mal_ids=list(outcome['candidate_mal_ids']),
        exact_episodes=count('exact'), unresolved_episodes=count('unresolved'),
        not_on_mal_episodes=count('not_on_mal'), note=outcome.get('note'), input_hash=input_hash,
        pipeline_version=pipeline_version, checked_at=checked_at)


def episode_rows(show: dict, outcome: dict) -> List[dict]:
    rows = []
    for position, ep in enumerate(show['episodes'], 1):
        result = outcome['episodes'][ep['id']]
        rows.append(dict(
            fancaps_episode_id=ep['id'], fancaps_bangumi_id=show['id'], position=position, fancaps_title=ep['title'],
            fancaps_url=ep['url'], image_count=show['shots'][position - 1], status=result['status'],
            mal_pairs=_pairs(result['pairs']), evidence=result.get('evidence'), note=result.get('note')))
    return rows


def referenced_ids(outcome: dict) -> List[int]:
    """Every MAL entry an outcome points to, whether proven or only a candidate."""
    ids = list(outcome['mal_ids']) + list(outcome['candidate_mal_ids'])
    for result in outcome['episodes'].values():
        ids += [a for a, _ in result['pairs'] or []]
    return list(dict.fromkeys(ids))


def mal_records(entry: dict, fetched_at: str) -> tuple:
    """``(mal_anime row, [mal_episodes rows])`` of a fetched entry; the cover fields are filled in later."""
    anime = dict(
        mal_id=entry['mal_id'], mal_url=entry.get('url') or f'https://myanimelist.net/anime/{entry["mal_id"]}',
        title=entry.get('title'), title_english=entry.get('english'), title_japanese=entry.get('japanese'),
        type=entry.get('type'), episodes=entry.get('episodes'), status=entry.get('status'),
        aired_from=entry.get('aired_from') or None, aired_to=entry.get('aired_to') or None, year=entry.get('year'),
        season=entry.get('season'), duration_sec=entry.get('duration_sec'),
        studios=[dict(studio_id=s['id'], name=s['name'], url=s['url']) for s in entry.get('studios') or []],
        cover_path=None, cover_sha256=None,
        cover_source_url=entry.get('cover_url'), fetched_at=fetched_at)
    episodes = [dict(mal_anime_id=entry['mal_id'], mal_episode_id=e['n'], title=e.get('title'),
                     title_japanese=e.get('title_japanese'), aired=e.get('aired') or None,
                     duration_sec=e.get('duration'), recap=bool(e.get('recap')), filler=bool(e.get('filler')),
                     url=e.get('url')) for e in entry.get('ep_list') or [] if e.get('n') is not None]
    return anime, episodes


class Store:
    """Every result so far, keyed the way the tables are."""

    def __init__(self):
        self.bangumi: Dict[int, dict] = {}
        self.episodes: Dict[int, List[dict]] = {}
        self.anime: Dict[int, dict] = {}
        self.anime_episodes: Dict[int, List[dict]] = {}

    @classmethod
    def from_tables(cls, tables: Tables) -> 'Store':
        store = cls()
        for row in tables.bangumi:
            store.bangumi[row['fancaps_bangumi_id']] = row
        for row in tables.episodes:
            store.episodes.setdefault(row['fancaps_bangumi_id'], []).append(row)
        for rows in store.episodes.values():
            rows.sort(key=lambda r: r['position'])
        for row in tables.mal_anime:
            store.anime[row['mal_id']] = row
        for row in tables.mal_episodes:
            store.anime_episodes.setdefault(row['mal_anime_id'], []).append(row)
        return store

    def put_show(self, bangumi: dict, episodes: List[dict]):
        self.bangumi[bangumi['fancaps_bangumi_id']] = bangumi
        self.episodes[bangumi['fancaps_bangumi_id']] = episodes

    def put_anime(self, anime: dict, episodes: List[dict]):
        """Add or refresh an entry. A cover that is already in the repository (its path known, its hash maybe
        not) keeps the hash recorded earlier, and an earlier cover is kept when the source image is the same."""
        old = self.anime.get(anime['mal_id'])
        if old and old.get('cover_path') and old.get('cover_source_url') == anime.get('cover_source_url'):
            if not anime.get('cover_path') or anime['cover_path'] == old['cover_path']:
                anime = dict(anime, cover_path=old['cover_path'],
                             cover_sha256=anime.get('cover_sha256') or old['cover_sha256'])
        self.anime[anime['mal_id']] = anime
        self.anime_episodes[anime['mal_id']] = episodes

    def put_anime_row(self, anime: dict):
        """Refresh the metadata row of an entry the store already holds, keeping its episodes and its cover."""
        old = self.anime[anime['mal_id']]
        keep = {k: old[k] for k in ('cover_path', 'cover_sha256')} \
            if old.get('cover_source_url') == anime.get('cover_source_url') else {}
        self.anime[anime['mal_id']] = dict(anime, **keep)

    def set_cover(self, mal_id: int, path: Optional[str], sha256: Optional[str]):
        if mal_id in self.anime:
            self.anime[mal_id] = dict(self.anime[mal_id], cover_path=path, cover_sha256=sha256)

    def referenced(self) -> List[int]:
        ids = set()
        for row in self.bangumi.values():
            ids.update(row['mal_ids'])
            ids.update(row['candidate_mal_ids'])
        for rows in self.episodes.values():
            for row in rows:
                ids.update(p['anime_id'] for p in row['mal_pairs'])
        return sorted(ids)

    def tables(self) -> Tables:
        """The published tables: shows newest first, episodes by position, entries pruned to those referenced.

        Raises ``KeyError`` when a referenced entry is missing, which would be a bug in the caller.
        """
        wanted = self.referenced()
        missing = [i for i in wanted if i not in self.anime]
        if missing:
            raise KeyError(f'referenced MAL entries without a record: {missing[:10]}')
        bangumi = [self.bangumi[i] for i in sorted(self.bangumi, reverse=True)]
        episodes = [row for i in sorted(self.episodes, reverse=True) for row in self.episodes[i]]
        anime = [self.anime[i] for i in wanted]
        mal_episodes = [row for i in wanted for row in sorted(self.anime_episodes.get(i, []),
                                                              key=lambda r: r['mal_episode_id'])]
        return Tables(bangumi, episodes, anime, mal_episodes)


def dump_json(path: str, value) -> None:
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write('\n')


def chunks(items: List, size: int) -> Iterable[List]:
    for i in range(0, len(items), size):
        yield items[i:i + size]
