import json

import pandas as pd
import pytest

from inf.fancaps.movies import quick_dl as mq
from test.fancaps.test_quick_dl import check_commit, egress, make_jpeg, world  # noqa: F401 (fixtures)


def movie_row(image_id: int) -> dict:
    """A row with every column the movies index has."""
    return {'id': image_id,
            'url': f'https://cdni.fancaps.net/file/fancaps-movieimages/{image_id}.jpg',
            'thumbnail_url': f'https://mvt.fancaps.net/{image_id}.jpg',
            'movie_id': image_id // 100, 'movie_name': f'Movie {image_id // 100} (2001)',
            'movie_url': f'https://fancaps.net/movies/MovieImages.php?name=x&movieid={image_id // 100}'}


def run_movies(world, **kw):  # noqa: F811
    world.run(baseline_repository=None, cdn_url=mq.MOVIE_CDN_URL, index_file=mq.MOVIE_INDEX_FILE,
              readme_writer=mq.write_movies_readme, **kw)


@pytest.mark.unittest
class TestMoviesSync:
    def test_every_image_of_the_index_is_a_candidate_and_no_baseline_is_kept(self, world):  # noqa: F811
        world.rows = [movie_row(i) for i in (130, 120, 110, 1, 2, 3)]  # 1-4 are the anime baseline ids of the fixture
        run_movies(world)
        assert len(world.uploads) == 1
        commit = world.uploads[0][1]
        table, meta, _ = check_commit(commit)
        assert sorted(table['id']) == [1, 2, 3, 110, 120, 130]
        assert not (commit / 'glob_exist_ids.json').exists()
        assert all('/fancaps-movieimages/' in u for u in world.egress.origin.urls)

    def test_rows_carry_the_movie_columns_and_the_movie_cdn_address(self, world):  # noqa: F811
        world.rows = [movie_row(i) for i in (2101, 2102)]
        run_movies(world)
        table, _, _ = check_commit(world.uploads[0][1])
        assert list(table.columns) == ['id', 'filename', 'volume_file', 'file_size', 'mimetype', 'file_ext', 'width',
                                       'height', 'md5', 'file_url', 'url', 'thumbnail_url', 'movie_id', 'movie_name',
                                       'movie_url']
        for source in world.rows:
            stored = table[table['id'] == source['id']].iloc[0]
            for column, value in source.items():
                assert stored[column] == value, column
            assert stored['file_url'] == f'https://cdni.fancaps.net/file/fancaps-movieimages/{source["id"]}.jpg'
            assert stored['file_size'] == len(make_jpeg(source['id']))

    def test_a_second_run_adds_only_the_new_images_as_the_next_volume(self, world):  # noqa: F811
        world.rows = [movie_row(i) for i in range(500, 510)]
        run_movies(world)
        world.rows = [movie_row(i) for i in range(500, 516)]
        world.egress.origin.calls.clear()
        run_movies(world)
        assert len(world.uploads) == 2
        table, meta, members = check_commit(world.uploads[1][1], earlier=[world.uploads[0][1]])
        assert sorted(world.egress.origin.calls) == list(range(510, 516))
        assert sorted(table['id']) == list(range(500, 516)) and table['id'].is_unique
        assert meta['max_volume_id'] == 2
        assert set(table[table['id'] >= 510]['volume_file']) == {'images/0/002.tar'}

    def test_a_gone_image_is_recorded_bad_and_not_asked_again(self, world):  # noqa: F811
        world.rows = [movie_row(i) for i in (700, 701, 702)]
        world.egress.origin.set(701, 404)
        run_movies(world)
        _, meta, _ = check_commit(world.uploads[0][1])
        assert meta['bad_image_ids'] == [701]
        world.egress.origin.calls.clear()
        run_movies(world)
        assert world.egress.origin.calls == [] and len(world.uploads) == 1  # nothing left: no commit at all

    def test_the_readme_describes_the_movies_collection(self, world):  # noqa: F811
        world.rows = [movie_row(i) for i in (300, 301, 410)]
        run_movies(world)
        text = (world.uploads[0][1] / 'README.md').read_text()
        assert '# Fancaps Anime Movies Staging Download Dataset' in text
        assert 'whole collection on its own' in text and 'glob_exist_ids' not in text
        assert 'from 2 movies' in text and 'movie_name' in text
        table = pd.read_parquet(world.uploads[0][1] / 'table.parquet')
        assert f'There are {len(table)} images' in text
        assert json.loads((world.uploads[0][1] / 'meta.json').read_text())['max_volume_id'] == 1


@pytest.mark.unittest
def test_the_command_line_maps_onto_the_shared_download(monkeypatch):
    from types import SimpleNamespace
    from click.testing import CliRunner
    seen = {}
    monkeypatch.setattr(mq, 'sync', lambda **kw: seen.update(kw))
    monkeypatch.setattr(mq, 'faulthandler', SimpleNamespace(enable=lambda: None, register=lambda *a, **k: None))
    result = CliRunner().invoke(mq.cli, ['-V', '1', '-R', '2.0', '--dry-run'])
    assert result.exit_code == 0, result.output
    assert seen['repository'] == 'deepghs/fancaps_anime_movies_newest_dl'
    assert seen['src_repository'] == 'deepghs/fancaps_anime_movies_index'
    assert seen['baseline_repository'] is None and seen['index_file'] == 'movies.parquet'
    assert seen['cdn_url'] == mq.MOVIE_CDN_URL and seen['readme_writer'] is mq.write_movies_readme
    assert seen['max_volumes'] == 1 and seen['rate_per_ip'] == 2.0 and seen['dry_run'] is True
