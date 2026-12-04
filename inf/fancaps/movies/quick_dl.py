"""Staging download stage for the Fancaps movies section.

Pull the original image bytes of the screenshots listed in ``deepghs/fancaps_anime_movies_index`` and pack them into
hfutils-indexed tar volumes inside a private staging repository (default ``deepghs/fancaps_anime_movies_newest_dl``).
It is the movies counterpart of :mod:`inf.fancaps.quick_dl` and runs the very same download: the same egress pool,
pacing, response checks, volume planning and one consistent commit per volume. Three things differ:

* The images live under another CDN path, ``cdni.fancaps.net/file/fancaps-movieimages/{id}.jpg``. Measured on
  2026-12-03 it behaves like the anime path: JPEG to Safari fingerprints, original bytes under a random query,
  404 with a small JSON body for an id that does not exist. Movie frames are larger (about 140 KB on average,
  many at 1920x1080), and all-black opening and closing frames are real images that are byte for byte identical
  across films.
* The index is ``movies.parquet``, whose columns describe a movie instead of a show and an episode
  (``movie_id``, ``movie_name``, ``movie_url``). Every column is carried into the table unchanged, as in the anime job.
* There is no older collection of movie images, so there is no baseline: every image the index lists is a
  candidate and the repository is the whole collection on its own.

Layout published to the staging repository
==========================================

::

    images/
      0/001.tar        hfutils-indexed tar volume
      0/001.json       sibling sidecar -- per-entry {offset,size,sha256}
      ...
    table.parquet      one row per image written into a volume
    meta.json          {max_volume_id, bad_image_ids}
    README.md          statistics, coverage and usage
"""
import datetime
import faulthandler
import signal
from typing import Optional

import click
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from ditk import logging
from hbutils.string import plural_word
from hfutils.utils import number_to_tag

from ..quick_dl import download_options, sync, _size_text

#: Image CDN url of one movie screenshot.
MOVIE_CDN_URL = 'https://cdni.fancaps.net/file/fancaps-movieimages/{id}.jpg'
#: The file of the movies index that lists the images.
MOVIE_INDEX_FILE = 'movies.parquet'
DEFAULT_REPOSITORY = 'deepghs/fancaps_anime_movies_newest_dl'
DEFAULT_SRC_REPOSITORY = 'deepghs/fancaps_anime_movies_index'


def write_movies_readme(md_file: str, table: pa.Table, bad_image_ids: set, max_volume_id: int, src_repository: str,
                        repository: str, baseline_repository: Optional[str] = None,
                        baseline: Optional[np.ndarray] = None, glob_exist_ids_file: Optional[str] = None):
    """The README of the movies staging repository; same arguments as :func:`inf.fancaps.quick_dl.write_readme`."""
    n_rows = table.num_rows
    total_bytes = int(pc.sum(table.column('file_size')).as_py() or 0) if n_rows else 0
    columns = table.column_names
    current_time = datetime.datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S %Z')
    with open(md_file, 'w') as f:
        print('---', file=f)
        print('license: other', file=f)
        print('task_categories:', file=f)
        print('- image-classification', file=f)
        print('- zero-shot-image-classification', file=f)
        print('- text-to-image', file=f)
        print('language:', file=f)
        print('- en', file=f)
        print('- ja', file=f)
        print('tags:', file=f)
        print('- art', file=f)
        print('- anime', file=f)
        print('- movie', file=f)
        print('size_categories:', file=f)
        print(f'- {number_to_tag(n_rows)}', file=f)
        print('annotations_creators:', file=f)
        print('- no-annotation', file=f)
        print('source_datasets:', file=f)
        print('- fancaps', file=f)
        print('---', file=f)
        print('', file=f)

        print('# Fancaps Anime Movies Staging Download Dataset', file=f)
        print('', file=f)
        print(f'Raw original screenshots of the anime movies on [Fancaps](https://fancaps.net/movies/) listed in '
              f'`{src_repository}`. This repository is a staging area for the repack stage, filled the same way as '
              f'the anime episode staging repository.', file=f)
        print('', file=f)

        print('# Coverage: what is here, what is not', file=f)
        print('', file=f)
        print(f'No other collection stores Fancaps movie screenshots, so nothing is excluded: every image '
              f'`{src_repository}` lists is a candidate, and this repository is the **whole collection on its own**. '
              f'The index only lists the movies it judged to be anime (live action and Western animation are left '
              f'out there), so this repository holds exactly those. Candidates are downloaded from the lowest id to '
              f'the highest, so the stored ids grow monotonically with the volume number, and every later run adds '
              f'the images the index has gained since.', file=f)
        print('', file=f)
        print('Images the CDN no longer serves are recorded in `meta.json` instead (see below), so the stored ids plus '
              'the bad ids cover every id of the index snapshot a run started from.', file=f)
        print('', file=f)

        print('# How to fetch one image', file=f)
        print('', file=f)
        print('The volumes are hfutils-indexed tar stores, so a single image is a range request rather than a '
              'whole-tar download. `table.parquet` says which tar holds an image:', file=f)
        print('', file=f)
        print('```python', file=f)
        print('import pandas as pd', file=f)
        print('from huggingface_hub import hf_hub_download', file=f)
        print('from hfutils.index import hf_tar_file_download', file=f)
        print('', file=f)
        print('', file=f)
        print('def fetch(image_id: int, dst: str) -> None:', file=f)
        print('    """Download one original into dst."""', file=f)
        print(f'    table = pd.read_parquet(hf_hub_download(repo_id="{repository}", repo_type="dataset",', file=f)
        print('                                            filename="table.parquet"))', file=f)
        print('    row = table[table["id"] == image_id].iloc[0]', file=f)
        print(f'    hf_tar_file_download(repo_id="{repository}", repo_type="dataset",', file=f)
        print('                         archive_in_repo=row["volume_file"],', file=f)
        print('                         file_in_archive=row["filename"], local_file=dst)', file=f)
        print('```', file=f)
        print('', file=f)
        print('This repository is private and lives on a self-hosted endpoint: set `HF_ENDPOINT` to it and `HF_TOKEN` '
              'to a token with access.', file=f)
        print('', file=f)

        print('# Layout of this repository', file=f)
        print('', file=f)
        print('```text', file=f)
        print('images/0/001.tar     hfutils-indexed tar volume', file=f)
        print('images/0/001.json    sidecar: {filesize, hash, files: {name: {offset, size, sha256}}}', file=f)
        print('images/0/002.tar', file=f)
        print('...', file=f)
        print('table.parquet        one row per stored image', file=f)
        print('meta.json            {max_volume_id, bad_image_ids}', file=f)
        print('```', file=f)
        print('', file=f)
        print('Volumes are numbered from 1 and laid out as `images/{n // 1000}/{n % 1000:03d}.tar`. They are '
              'append-only: an existing volume is never rewritten, so any tar and sidecar you have already downloaded '
              'stays valid forever and only new volumes need fetching on an update. Every commit carries one whole '
              'volume with its sidecar, the table, the meta file and this README, so the repository is consistent at '
              'every commit.', file=f)
        print('', file=f)
        print('`table.parquet` columns: ' + ', '.join(f'`{c}`' for c in columns) + '. `volume_file` and '
              '`filename` are the two you need to pull the bytes. `md5` is the md5 of the stored bytes and '
              '`file_size` their length; the index lists neither, so integrity at download time is the announced '
              'content length, the JPEG signature and a successful decode.', file=f)
        print('', file=f)
        print(f'Every column of the index `{src_repository}` is carried into this table unchanged, for the same '
              f'image id: nothing the index records about an image (its page and thumbnail urls, its movie id, name '
              f'and url, and any column the index gains later) is left out. `file_url` is the CDN address the bytes '
              f'came from, which is not the index\'s `url`.', file=f)
        print('', file=f)
        print('`meta.json` carries `bad_image_ids`: images the index lists but the CDN answers 404 or 410 for, or '
              'serves bytes that never decode. They will never appear here and are not worth retrying.', file=f)
        print('', file=f)

        print('# Information', file=f)
        print('', file=f)
        movies = ''
        if n_rows and 'movie_id' in columns:
            movies = f' from {plural_word(pc.count_distinct(table.column("movie_id")).as_py(), "movie")}'
        print(f'There are {plural_word(n_rows, "image")} in total across '
              f'{plural_word(max_volume_id, "volume")}, {_size_text(total_bytes)} of original bytes{movies}. '
              f'The maximum id is {int(pc.max(table.column("id")).as_py()) if n_rows else 0}. '
              f'{plural_word(len(bad_image_ids), "image")} are recorded as permanently unavailable. '
              f'Last updated at `{current_time}`.', file=f)
        print('', file=f)

        if n_rows:
            df_shown = table.slice(max(n_rows - 50, 0)).to_pandas().sort_values(by=['id'], ascending=[False])
            df_shown = df_shown[[c for c in ('id', 'volume_file', 'filename', 'width', 'height', 'file_size',
                                             'movie_id', 'movie_name') if c in df_shown.columns]]
            print(f'These are the {plural_word(len(df_shown), "most recent image")} (highest ids first):', file=f)
            print('', file=f)
            print(df_shown.to_markdown(index=False), file=f)
            print('', file=f)


@click.command(
    context_settings={'help_option_names': ['-h', '--help']},
    help='Download the Fancaps movie originals that the movies index lists into hfutils-indexed tar volumes of a '
         'private staging repository, lowest id first, one consistent commit per volume.',
)
@click.option('-r', '--repository', type=str, envvar='REMOTE_REPOSITORY_FC_MOVIES_DL', default=DEFAULT_REPOSITORY,
              show_default=True, help='Staging dataset repository.')
@click.option('-i', '--src-repository', type=str, envvar='REMOTE_REPOSITORY_FC_MOVIES',
              default=DEFAULT_SRC_REPOSITORY, show_default=True, help='Movies index repository to read images from.')
@download_options
def cli(repository: str, src_repository: str, **options):
    logging.try_init_root(logging.INFO)
    faulthandler.enable()
    faulthandler.register(signal.SIGUSR1, all_threads=True)  # `kill -USR1 <pid>` prints every thread's stack
    options['proxy_pool'] = options.get('proxy_pool') or None
    sync(repository=repository, src_repository=src_repository, baseline_repository=None,
         cdn_url=MOVIE_CDN_URL, index_file=MOVIE_INDEX_FILE, readme_writer=write_movies_readme, **options)


if __name__ == '__main__':
    cli()
