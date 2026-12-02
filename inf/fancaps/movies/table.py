"""The ``movies.parquet`` table: one row per screenshot of the movies that were taken in.

Six columns, sorted by ``id`` descending like the anime table::

    id, url, thumbnail_url, movie_id, movie_name, movie_url

There is no episode level in the movies section. The table is small (a few million rows at most), so it is
read and written as a whole instead of merged in streams.
"""
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .site import CDN_URL, Movie

COLUMNS = ['id', 'url', 'thumbnail_url', 'movie_id', 'movie_name', 'movie_url']
ROW_GROUP_SIZE = 1 << 20
SCHEMA = pa.schema([
    ('id', pa.int64()), ('url', pa.string()), ('thumbnail_url', pa.string()), ('movie_id', pa.int64()),
    ('movie_name', pa.string()), ('movie_url', pa.string()),
])


def empty_table() -> pa.Table:
    return SCHEMA.empty_table()


def movie_rows(movie: Movie, images: List[Tuple[int, str]]) -> pa.Table:
    """The rows of one finished movie."""
    n = len(images)
    return pa.table({
        'id': pa.array([i for i, _ in images], pa.int64()),
        'url': pa.array([CDN_URL.format(id=i) for i, _ in images], pa.string()),
        'thumbnail_url': pa.array([t for _, t in images], pa.string()),
        'movie_id': pa.array([movie.id] * n, pa.int64()),
        'movie_name': pa.array([movie.title] * n, pa.string()),
        'movie_url': pa.array([movie.url] * n, pa.string()),
    }, schema=SCHEMA)


def read_table(path: str) -> pa.Table:
    return pq.read_table(path).cast(SCHEMA)


def row_counts(table: pa.Table) -> Dict[int, int]:
    """``{movie id: rows}``."""
    if table.num_rows == 0:
        return {}
    ids, n = np.unique(table['movie_id'].to_numpy(), return_counts=True)
    return dict(zip(ids.tolist(), n.tolist()))


def replace_movies(table: pa.Table, fresh: Iterable[pa.Table], replaced: Iterable[int]) -> pa.Table:
    """``table`` without the rows of the ``replaced`` movies, plus the ``fresh`` rows, sorted by id descending.

    An image id that another movie of the table already holds is dropped from the fresh rows (the first
    holder keeps it), so the ids stay unique; the caller learns about it from the row counts.
    """
    replaced = set(replaced)
    if replaced and table.num_rows:
        keep = ~np.isin(table['movie_id'].to_numpy(), np.fromiter(replaced, dtype=np.int64))
        table = table.filter(pa.array(keep))
    fresh = [t for t in fresh if t.num_rows]
    if fresh:
        new = pa.concat_tables(fresh)
        if table.num_rows:
            new = new.filter(pa.array(~np.isin(new['id'].to_numpy(), table['id'].to_numpy())))
        _, first = np.unique(new['id'].to_numpy(), return_index=True)
        new = new.take(pa.array(np.sort(first)))
        table = pa.concat_tables([table, new])
    return table.sort_by([('id', 'descending')]) if table.num_rows else table


def write_table(table: pa.Table, path: str) -> None:
    table = table.cast(SCHEMA)
    if table.num_rows:
        table = table.sort_by([('id', 'descending')])
    pq.write_table(table, path, compression='snappy', use_dictionary=True,
                   row_group_size=ROW_GROUP_SIZE, write_statistics=True)


def check_table(path: str, counts: Dict[int, int]) -> None:
    """Layout, unique ids, descending order and per-movie row counts of a written table."""
    pf = pq.ParquetFile(path)
    if not pf.schema_arrow.equals(SCHEMA, check_metadata=False):
        raise ValueError(f'{path!r} has an unexpected schema: {pf.schema_arrow}')
    table = pf.read()
    ids = table['id'].to_numpy()
    if len(ids) > 1 and (ids[1:] >= ids[:-1]).any():
        raise ValueError(f'{path!r} is not strictly sorted by id descending (or repeats an id)')
    if row_counts(table) != {k: v for k, v in counts.items() if v}:
        raise ValueError(f'{path!r} does not hold the row counts the ledger records')
