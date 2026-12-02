"""The published tables of the movies MAL match and the in-memory store that produces them.

``movies.parquet``        one row per Fancaps movie of the index ledger, with the MAL entries it maps to
``mal_anime.parquet``     the MAL entries those rows point to (the schema of the anime match, payload included)
``mal_episodes.parquet``  the episodes of those entries that are not films (an OVA of several parts, say)

A movie has no episode level, so there is no episodes table. The store is the only thing a commit is built from;
:meth:`Store.tables` prunes it to exactly what is referenced.
"""
import os
from typing import Dict, List

import pyarrow as pa
import pyarrow.parquet as pq

from inf.fancaps.mal.tables import MAL_ANIME_SCHEMA, MAL_EPISODE_SCHEMA, conform

PIPELINE_VERSION = 1

MOVIE_SCHEMA = pa.schema([
    ('fancaps_movie_id', pa.int64()),
    ('fancaps_title', pa.string()),
    ('fancaps_url', pa.string()),
    ('fancaps_image_count', pa.int64()),
    ('status', pa.string()),
    ('method', pa.string()),
    ('index_reason', pa.string()),
    ('mal_ids', pa.list_(pa.int64())),
    ('candidate_mal_ids', pa.list_(pa.int64())),
    ('evidence', pa.string()),
    ('length', pa.string()),
    ('duration_ratio', pa.float64()),
    ('note', pa.string()),
    ('input_hash', pa.string()),
    ('pipeline_version', pa.int32()),
    ('index_checked_at', pa.string()),
])

SCHEMAS = {'movies': MOVIE_SCHEMA, 'mal_anime': MAL_ANIME_SCHEMA, 'mal_episodes': MAL_EPISODE_SCHEMA}
FILES = {name: f'{name}.parquet' for name in SCHEMAS}
STATUS_ORDER = ('exact', 'unresolved', 'not_on_mal')
EVIDENCE = ('title', 'duration', 'consensus', 'reviewed')
LENGTHS = ('ok', 'short', 'long')


class Tables:
    """The three tables as lists of plain dicts, sorted the way they are published."""

    def __init__(self, movies: List[dict], mal_anime: List[dict], mal_episodes: List[dict]):
        self.movies = movies
        self.mal_anime = mal_anime
        self.mal_episodes = mal_episodes

    def as_dict(self) -> Dict[str, List[dict]]:
        return dict(movies=self.movies, mal_anime=self.mal_anime, mal_episodes=self.mal_episodes)

    def write(self, directory: str) -> Dict[str, str]:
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
        return cls([], [], [])


class Store:
    """Every result so far, keyed the way the tables are."""

    def __init__(self):
        self.movies: Dict[int, dict] = {}
        self.anime: Dict[int, dict] = {}
        self.anime_episodes: Dict[int, List[dict]] = {}

    @classmethod
    def from_tables(cls, tables: Tables) -> 'Store':
        store = cls()
        for row in tables.movies:
            store.movies[row['fancaps_movie_id']] = row
        for row in tables.mal_anime:
            store.anime[row['mal_id']] = row
        for row in tables.mal_episodes:
            store.anime_episodes.setdefault(row['mal_anime_id'], []).append(row)
        return store

    def put_movie(self, row: dict) -> bool:
        """Record a movie row; returns whether it differs from the one already held."""
        changed = self.movies.get(row['fancaps_movie_id']) != row
        self.movies[row['fancaps_movie_id']] = row
        return changed

    def drop_movie(self, movie_id: int) -> bool:
        """Leave a movie out (reviewed as not anime); returns whether it was there."""
        return self.movies.pop(movie_id, None) is not None

    def put_anime(self, anime: dict, episodes: List[dict]):
        """Add or refresh an entry; a cover already in the repository is kept while its source image is the same."""
        old = self.anime.get(anime['mal_id'])
        if old and old.get('cover_path') and old.get('cover_source_url') == anime.get('cover_source_url'):
            if not anime.get('cover_path') or anime['cover_path'] == old['cover_path']:
                anime = dict(anime, cover_path=old['cover_path'],
                             cover_sha256=anime.get('cover_sha256') or old['cover_sha256'])
        self.anime[anime['mal_id']] = anime
        self.anime_episodes[anime['mal_id']] = episodes

    def referenced(self) -> List[int]:
        ids = set()
        for row in self.movies.values():
            ids.update(row['mal_ids'])
            ids.update(row['candidate_mal_ids'])
        return sorted(ids)

    def tables(self) -> Tables:
        """The published tables: movies newest first, entries pruned to those referenced.

        Raises ``KeyError`` when a referenced entry is missing, which would be a bug in the caller.
        """
        wanted = self.referenced()
        missing = [i for i in wanted if i not in self.anime]
        if missing:
            raise KeyError(f'referenced MAL entries without a record: {missing[:10]}')
        movies = [self.movies[i] for i in sorted(self.movies, reverse=True)]
        anime = [self.anime[i] for i in wanted]
        episodes = [row for i in wanted for row in sorted(self.anime_episodes.get(i, []),
                                                          key=lambda r: r['mal_episode_id'])]
        return Tables(movies, anime, episodes)


def summarize(tables: Tables) -> dict:
    movies = tables.movies
    status = {s: 0 for s in STATUS_ORDER}
    evidence: Dict[str, int] = {}
    for m in movies:
        status[m['status']] += 1
        if m['status'] == 'exact':
            evidence[m['evidence']] = evidence.get(m['evidence'], 0) + 1
    anime = {r['mal_id']: r for r in tables.mal_anime}
    studios = {s['mal_id'] for m in movies for i in m['mal_ids'] for s in anime[i].get('studios') or []}
    return dict(movies=len(movies), movies_by_status=status, evidence=dict(sorted(evidence.items())),
                mal_anime=len(tables.mal_anime), mal_episodes=len(tables.mal_episodes),
                covers=sum(1 for r in tables.mal_anime if r['cover_path']), studios=len(studios),
                images=sum(m['fancaps_image_count'] for m in movies if m['status'] != 'not_on_mal'))
