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

from .safety import MAL_HOSTS, host_in
from .text import parse_duration

#: 2: the deterministic rule was made strict; shows it decided under version 1 are decided again.
PIPELINE_VERSION = 2
#: Shows decided by the judges under this version or later stay valid; rule decisions need PIPELINE_VERSION.
COMPATIBLE_VERSION = 1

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
    ('reviewed_at', pa.string()),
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

#: A named thing of the MyAnimeList data (studio, producer, genre, theme, ...), as Jikan writes it.
_NAMED = pa.struct([('mal_id', pa.int64()), ('type', pa.string()), ('name', pa.string()), ('url', pa.string())])
_LINK = pa.struct([('name', pa.string()), ('url', pa.string())])

#: One MAL entry, every field of the ``/anime/{id}/full`` object in a typed column, and the object itself, as it
#: was received, in ``raw_json``. All typed columns are derived from ``raw_json`` (the audit checks they agree).
MAL_ANIME_SCHEMA = pa.schema([
    ('mal_id', pa.int64()),
    ('mal_url', pa.string()),
    ('title', pa.string()),
    ('title_english', pa.string()),
    ('title_japanese', pa.string()),
    ('title_synonyms', pa.list_(pa.string())),
    ('titles', pa.list_(pa.struct([('type', pa.string()), ('title', pa.string())]))),
    ('type', pa.string()),
    ('source', pa.string()),
    ('episodes', pa.int32()),
    ('status', pa.string()),
    ('airing', pa.bool_()),
    ('aired_from', pa.string()),
    ('aired_to', pa.string()),
    ('aired_string', pa.string()),
    ('duration_sec', pa.int32()),
    ('duration_text', pa.string()),
    ('rating', pa.string()),
    ('score', pa.float64()),
    ('scored_by', pa.int64()),
    ('rank', pa.int64()),
    ('popularity', pa.int64()),
    ('members', pa.int64()),
    ('favorites', pa.int64()),
    ('synopsis', pa.string()),
    ('background', pa.string()),
    ('season', pa.string()),
    ('year', pa.int32()),
    ('broadcast', pa.struct([('day', pa.string()), ('time', pa.string()), ('timezone', pa.string()),
                             ('string', pa.string())])),
    ('approved', pa.bool_()),
    ('trailer', pa.struct([('youtube_id', pa.string()), ('url', pa.string()), ('embed_url', pa.string())])),
    ('producers', pa.list_(_NAMED)),
    ('licensors', pa.list_(_NAMED)),
    ('studios', pa.list_(_NAMED)),
    ('genres', pa.list_(_NAMED)),
    ('explicit_genres', pa.list_(_NAMED)),
    ('themes', pa.list_(_NAMED)),
    ('demographics', pa.list_(_NAMED)),
    ('relations', pa.list_(pa.struct([('relation', pa.string()), ('entries', pa.list_(_NAMED))]))),
    ('theme_openings', pa.list_(pa.string())),
    ('theme_endings', pa.list_(pa.string())),
    ('external', pa.list_(_LINK)),
    ('streaming', pa.list_(_LINK)),
    ('moreinfo', pa.string()),
    ('image_jpg_url', pa.string()),
    ('image_jpg_small_url', pa.string()),
    ('image_jpg_large_url', pa.string()),
    ('image_webp_url', pa.string()),
    ('image_webp_small_url', pa.string()),
    ('image_webp_large_url', pa.string()),
    ('cover_path', pa.string()),
    ('cover_sha256', pa.string()),
    ('cover_source_url', pa.string()),
    ('fetched_at', pa.string()),
    ('episodes_fetched_at', pa.string()),
    ('raw_json', pa.string()),
])

#: One episode of a MAL entry, every field of the ``/anime/{id}/episodes`` object, and the object itself.
MAL_EPISODE_SCHEMA = pa.schema([
    ('mal_anime_id', pa.int64()),
    ('mal_episode_id', pa.int32()),
    ('title', pa.string()),
    ('title_japanese', pa.string()),
    ('title_romanji', pa.string()),
    ('aired', pa.string()),
    ('duration_sec', pa.int32()),
    ('score', pa.float64()),
    ('recap', pa.bool_()),
    ('filler', pa.bool_()),
    ('synopsis', pa.string()),
    ('url', pa.string()),
    ('forum_url', pa.string()),
    ('replies', pa.int64()),
    ('image_url', pa.string()),
    ('fetched_at', pa.string()),
    ('raw_json', pa.string()),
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
EVIDENCE = ('title', 'label', 'duration', 'consensus', 'reviewed')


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
        pipeline_version=pipeline_version, checked_at=checked_at, reviewed_at=outcome.get('reviewed_at'))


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


def dump_raw(value) -> str:
    """The payload as published: compact, keys sorted, so the same payload is always the same text."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def _int(value) -> Optional[int]:
    try:
        return None if value is None or isinstance(value, bool) else int(value)
    except (TypeError, ValueError):
        return None


def _float(value) -> Optional[float]:
    try:
        return None if value is None or isinstance(value, bool) else float(value)
    except (TypeError, ValueError):
        return None


def _text(value) -> Optional[str]:
    return None if value is None else str(value)


def _named(items, producer_url: Optional[str] = None) -> List[dict]:
    """A list of Jikan's named things. A URL is kept only when it points to MyAnimeList; ``producer_url`` (a
    template with ``{id}``) is the page to fall back to, as for the studios the pages link to."""
    out = []
    for item in items or []:
        if not isinstance(item, dict) or _int(item.get('mal_id')) is None:
            continue
        url = item.get('url') if host_in(item.get('url'), MAL_HOSTS) else None
        if url is None and producer_url:
            url = producer_url.format(id=_int(item['mal_id']))
        out.append(dict(mal_id=_int(item['mal_id']), type=_text(item.get('type')),
                        name=_text(item.get('name')), url=url))
    return out


def _links(items) -> List[dict]:
    return [dict(name=_text(i.get('name')), url=_text(i.get('url'))) for i in items or [] if isinstance(i, dict)]


def anime_row(entry: dict) -> dict:
    """The row of a fetched entry: every typed column derived from the payload it carries. The cover fields are
    filled in later."""
    x = entry['raw']
    aired, broadcast, trailer = x.get('aired') or {}, x.get('broadcast') or {}, x.get('trailer') or {}
    images = x.get('images') or {}
    jpg, webp = images.get('jpg') or {}, images.get('webp') or {}
    theme = x.get('theme') or {}
    mal_id = _int(x['mal_id'])
    return dict(
        mal_id=mal_id, mal_url=entry.get('url') or f'https://myanimelist.net/anime/{mal_id}',
        title=_text(x.get('title')), title_english=_text(x.get('title_english')),
        title_japanese=_text(x.get('title_japanese')),
        title_synonyms=[str(t) for t in x.get('title_synonyms') or []],
        titles=[dict(type=_text(t.get('type')), title=_text(t.get('title'))) for t in x.get('titles') or []
                if isinstance(t, dict)],
        type=_text(x.get('type')), source=_text(x.get('source')), episodes=_int(x.get('episodes')),
        status=_text(x.get('status')), airing=x.get('airing') if isinstance(x.get('airing'), bool) else None,
        aired_from=(aired.get('from') or '')[:10] or None, aired_to=(aired.get('to') or '')[:10] or None,
        aired_string=_text(aired.get('string')), duration_sec=parse_duration(x.get('duration')),
        duration_text=_text(x.get('duration')), rating=_text(x.get('rating')), score=_float(x.get('score')),
        scored_by=_int(x.get('scored_by')), rank=_int(x.get('rank')), popularity=_int(x.get('popularity')),
        members=_int(x.get('members')), favorites=_int(x.get('favorites')), synopsis=_text(x.get('synopsis')),
        background=_text(x.get('background')), season=_text(x.get('season')), year=_int(x.get('year')),
        broadcast=dict(day=_text(broadcast.get('day')), time=_text(broadcast.get('time')),
                       timezone=_text(broadcast.get('timezone')), string=_text(broadcast.get('string'))),
        approved=x.get('approved') if isinstance(x.get('approved'), bool) else None,
        trailer=dict(youtube_id=_text(trailer.get('youtube_id')), url=_text(trailer.get('url')),
                     embed_url=_text(trailer.get('embed_url'))),
        producers=_named(x.get('producers')), licensors=_named(x.get('licensors')),
        studios=_named(x.get('studios'), 'https://myanimelist.net/anime/producer/{id}'),
        genres=_named(x.get('genres')), explicit_genres=_named(x.get('explicit_genres')),
        themes=_named(x.get('themes')), demographics=_named(x.get('demographics')),
        relations=[dict(relation=_text(g.get('relation')), entries=_named(g.get('entry')))
                   for g in x.get('relations') or [] if isinstance(g, dict)],
        theme_openings=[str(t) for t in theme.get('openings') or []],
        theme_endings=[str(t) for t in theme.get('endings') or []],
        external=_links(x.get('external')), streaming=_links(x.get('streaming')), moreinfo=_text(x.get('moreinfo')),
        image_jpg_url=_text(jpg.get('image_url')), image_jpg_small_url=_text(jpg.get('small_image_url')),
        image_jpg_large_url=_text(jpg.get('large_image_url')), image_webp_url=_text(webp.get('image_url')),
        image_webp_small_url=_text(webp.get('small_image_url')),
        image_webp_large_url=_text(webp.get('large_image_url')),
        cover_path=None, cover_sha256=None, cover_source_url=_text(jpg.get('image_url')),
        fetched_at=entry['fetched_at'], episodes_fetched_at=entry.get('episodes_fetched_at'), raw_json=dump_raw(x))


def episode_rows_of(entry: dict) -> List[dict]:
    """The rows of the episodes of a fetched entry, each with the payload it came from and its sampling time."""
    rows, seen = [], set()
    for e in entry.get('ep_raw') or []:
        number = _int(e.get('mal_id'))
        if number is None or number in seen:
            continue
        seen.add(number)
        images = e.get('images') if isinstance(e.get('images'), dict) else {}
        image = (images.get('jpg') or {}).get('image_url')
        rows.append(dict(
            mal_anime_id=_int(entry['mal_id']), mal_episode_id=number, title=_text(e.get('title')),
            title_japanese=_text(e.get('title_japanese')), title_romanji=_text(e.get('title_romanji')),
            aired=_text(e.get('aired')), duration_sec=_int(e.get('duration')), score=_float(e.get('score')),
            recap=bool(e.get('recap')), filler=bool(e.get('filler')), synopsis=_text(e.get('synopsis')),
            url=e.get('url') if host_in(e.get('url'), MAL_HOSTS) else None,
            forum_url=e.get('forum_url') if host_in(e.get('forum_url'), MAL_HOSTS) else None,
            replies=_int(e.get('replies')), image_url=_text(image), fetched_at=entry['episodes_fetched_at'],
            raw_json=dump_raw(e)))
    return rows


def mal_records(entry: dict) -> tuple:
    """``(mal_anime row, [mal_episodes rows])`` of an entry fetched from the mirror."""
    return anime_row(entry), episode_rows_of(entry)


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

    def view(self) -> 'Store':
        """A copy to publish from: shows can be replaced in it (see :mod:`.conflicts`) without touching this
        store, whose rows are never changed in place."""
        view = Store()
        view.bangumi, view.episodes = dict(self.bangumi), dict(self.episodes)
        view.anime, view.anime_episodes = self.anime, self.anime_episodes
        return view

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
