import copy
import json

import pytest

from inf.fancaps.mal.audit import check_tables
from inf.fancaps.mal.tables import (MAL_ANIME_SCHEMA, MAL_EPISODE_SCHEMA, Store, Tables, anime_row, dump_raw,
                                    episode_rows_of, mal_records)
from test.fancaps.test_malmatch_pages import _show

FETCHED, EPISODES_FETCHED = '2026-12-02T01:02:03Z', '2026-12-02T01:02:09Z'


def _named(mal_id, name, kind='anime', path='producer'):
    return dict(mal_id=mal_id, type=kind, name=name, url=f'https://myanimelist.net/anime/{path}/{mal_id}/X')


@pytest.fixture()
def raw():
    """A payload shaped like Jikan's ``/anime/{id}/full``."""
    return {
        'mal_id': 12189, 'url': 'https://myanimelist.net/anime/12189/Hyouka',
        'images': {'jpg': {'image_url': 'https://cdn.myanimelist.net/images/anime/1/a.jpg',
                           'small_image_url': 'https://cdn.myanimelist.net/images/anime/1/at.jpg',
                           'large_image_url': 'https://cdn.myanimelist.net/images/anime/1/al.jpg'},
                   'webp': {'image_url': 'https://cdn.myanimelist.net/images/anime/1/a.webp',
                            'small_image_url': 'https://cdn.myanimelist.net/images/anime/1/at.webp',
                            'large_image_url': 'https://cdn.myanimelist.net/images/anime/1/al.webp'}},
        'trailer': {'youtube_id': 'abc', 'url': 'https://www.youtube.com/watch?v=abc',
                    'embed_url': 'https://www.youtube.com/embed/abc', 'images': {'image_url': 'x'}},
        'approved': True,
        'titles': [{'type': 'Default', 'title': 'Hyouka'}, {'type': 'Japanese', 'title': '氷菓'}],
        'title': 'Hyouka', 'title_english': 'Hyouka', 'title_japanese': '氷菓', 'title_synonyms': ['Hyou-ka'],
        'type': 'TV', 'source': 'Novel', 'episodes': 22, 'status': 'Finished Airing', 'airing': False,
        'aired': {'from': '2012-04-23T00:00:00+00:00', 'to': '2012-09-17T00:00:00+00:00',
                  'prop': {'from': {'day': 23, 'month': 4, 'year': 2012}}, 'string': 'Apr 23, 2012 to Sep 17, 2012'},
        'duration': '24 min per ep', 'rating': 'PG-13 - Teens 13 or older', 'score': 8.09, 'scored_by': 1_000_000,
        'rank': 360, 'popularity': 46, 'members': 1_600_000, 'favorites': 60_000,
        'synopsis': 'Energy-conservative Oreki ...', 'background': None, 'season': 'spring', 'year': 2012,
        'broadcast': {'day': 'Sundays', 'time': '01:05', 'timezone': 'Asia/Tokyo', 'string': 'Sundays at 01:05 (JST)'},
        'producers': [_named(1, 'Lantis'), dict(mal_id=2, type='anime', name='Odd', url='https://evil.example/2')],
        'licensors': [_named(3, 'Funimation')], 'studios': [_named(2, 'Kyoto Animation')],
        'genres': [_named(7, 'Mystery', path='genre')], 'explicit_genres': [],
        'themes': [_named(18, 'School', path='genre')],
        'demographics': [],
        'relations': [{'relation': 'Side story', 'entry': [dict(mal_id=13469, type='anime', name='Hyouka: Extra',
                                                                url='https://myanimelist.net/anime/13469/X')]}],
        'theme': {'openings': ['1: "Yasashisa no Riyuu" by ChouCho'], 'endings': ['1: "Madoromi no Yakusoku"']},
        'external': [{'name': 'Official Site', 'url': 'https://hyouka-anime.com/'}],
        'streaming': [{'name': 'Crunchyroll', 'url': 'https://crunchyroll.com/x'}], 'moreinfo': 'See also ...',
    }


@pytest.fixture()
def entry(raw):
    return {'mal_id': 12189, 'url': raw['url'], 'raw': raw, 'fetched_at': FETCHED,
            'episodes_fetched_at': EPISODES_FETCHED,
            'ep_raw': [
                {'mal_id': 1, 'url': 'https://myanimelist.net/anime/12189/Hyouka/episode/1', 'title': 'The Return',
                 'title_japanese': '伝統', 'title_romanji': 'Dentou', 'duration': 1440,
                 'aired': '2012-04-23T00:00:00+00:00',
                 'score': 4.17, 'filler': False, 'recap': True, 'synopsis': 'At the request ...', 'replies': 502,
                 'forum_url': 'https://myanimelist.net/forum/?topicid=1',
                 'images': {'jpg': {'image_url': 'https://x/e.jpg'}}},
                {'mal_id': 2, 'title': 'Two', 'images': 'broken', 'url': 'https://evil.example/e', 'duration': None},
                {'mal_id': 1, 'title': 'duplicate of one'}, {'title': 'no number'}]}


@pytest.mark.unittest
class TestAnimeRow:
    def test_every_scalar_of_the_payload_has_its_column(self, entry):
        row = anime_row(entry)
        assert (row['mal_id'], row['title'], row['title_english'], row['title_japanese']) == (
            12189, 'Hyouka', 'Hyouka', '氷菓')
        assert (row['type'], row['source'], row['episodes'], row['status'], row['airing']) == (
            'TV', 'Novel', 22, 'Finished Airing', False)
        assert (row['score'], row['scored_by'], row['rank'], row['popularity'], row['members'], row['favorites']) == (
            8.09, 1_000_000, 360, 46, 1_600_000, 60_000)
        assert (row['season'], row['year'], row['rating'], row['approved']) == (
            'spring', 2012, 'PG-13 - Teens 13 or older', True)
        assert (row['synopsis'], row['background'], row['moreinfo']) == (
            'Energy-conservative Oreki ...', None, 'See also ...')
        assert (row['duration_text'], row['duration_sec']) == ('24 min per ep', 1440)
        assert (row['aired_from'], row['aired_to'], row['aired_string']) == (
            '2012-04-23', '2012-09-17', 'Apr 23, 2012 to Sep 17, 2012')

    def test_the_structured_parts_are_kept(self, entry):
        row = anime_row(entry)
        assert row['title_synonyms'] == ['Hyou-ka'] and row['titles'][1] == dict(type='Japanese', title='氷菓')
        assert row['broadcast'] == dict(day='Sundays', time='01:05', timezone='Asia/Tokyo',
                                        string='Sundays at 01:05 (JST)')
        assert row['trailer'] == dict(youtube_id='abc', url='https://www.youtube.com/watch?v=abc',
                                      embed_url='https://www.youtube.com/embed/abc')
        assert [s['name'] for s in row['studios']] == ['Kyoto Animation']
        assert [g['name'] for g in row['genres']] == ['Mystery'] and row['themes'][0]['name'] == 'School'
        assert row['explicit_genres'] == [] and row['demographics'] == []
        assert row['relations'][0]['relation'] == 'Side story' and row['relations'][0]['entries'][0]['mal_id'] == 13469
        assert row['theme_openings'] == ['1: "Yasashisa no Riyuu" by ChouCho']
        assert row['theme_endings'] == ['1: "Madoromi no Yakusoku"']
        assert row['external'][0] == dict(name='Official Site', url='https://hyouka-anime.com/')
        assert row['streaming'][0]['name'] == 'Crunchyroll'
        assert row['image_jpg_url'].endswith('a.jpg') and row['image_webp_large_url'].endswith('al.webp')
        assert row['cover_source_url'] == row['image_jpg_url']

    def test_a_link_off_myanimelist_is_not_kept_but_a_studio_falls_back_to_its_page(self, entry):
        entry['raw']['studios'] = [dict(mal_id=2, type='anime', name='K', url='https://evil.example/2')]
        row = anime_row(entry)
        assert [p['url'] for p in row['producers']] == ['https://myanimelist.net/anime/producer/1/X', None]
        assert row['studios'][0]['url'] == 'https://myanimelist.net/anime/producer/2'

    def test_the_payload_is_kept_whole_and_the_sampling_times_are_recorded(self, entry, raw):
        row = anime_row(entry)
        assert json.loads(row['raw_json']) == raw
        assert row['fetched_at'] == FETCHED and row['episodes_fetched_at'] == EPISODES_FETCHED

    def test_the_payload_text_does_not_depend_on_key_order(self, raw):
        assert dump_raw(raw) == dump_raw(dict(reversed(list(raw.items()))))

    def test_a_sparse_payload_still_gives_a_full_row(self):
        row = anime_row({'mal_id': 5, 'raw': {'mal_id': 5, 'title': 'Bare'}, 'fetched_at': FETCHED})
        assert set(row) == {f.name for f in MAL_ANIME_SCHEMA}
        assert row['title'] == 'Bare' and row['mal_url'] == 'https://myanimelist.net/anime/5'
        assert row['studios'] == [] and row['score'] is None and row['episodes_fetched_at'] is None


@pytest.mark.unittest
class TestEpisodeRows:
    def test_every_field_of_an_episode_has_its_column(self, entry):
        row = episode_rows_of(entry)[0]
        assert set(row) == {f.name for f in MAL_EPISODE_SCHEMA}
        assert (row['mal_anime_id'], row['mal_episode_id'], row['title'], row['title_japanese'],
                row['title_romanji']) == (12189, 1, 'The Return', '伝統', 'Dentou')
        assert (row['aired'], row['duration_sec'], row['score'], row['recap'], row['filler']) == (
            '2012-04-23T00:00:00+00:00', 1440, 4.17, True, False)
        assert row['synopsis'] == 'At the request ...' and row['replies'] == 502
        assert row['forum_url'] == 'https://myanimelist.net/forum/?topicid=1' and row['image_url'] == 'https://x/e.jpg'
        assert row['fetched_at'] == EPISODES_FETCHED and json.loads(row['raw_json'])['mal_id'] == 1

    def test_unusable_episodes_are_left_out_and_foreign_links_are_not_kept(self, entry):
        rows = episode_rows_of(entry)
        assert [r['mal_episode_id'] for r in rows] == [1, 2]  # the duplicate and the one without a number are gone
        assert rows[1]['url'] is None and rows[1]['image_url'] is None

    def test_an_entry_without_episodes_has_no_rows(self, raw):
        assert episode_rows_of({'mal_id': 1, 'raw': raw, 'fetched_at': FETCHED, 'ep_raw': []}) == []
        assert mal_records({'mal_id': 12189, 'raw': raw, 'fetched_at': FETCHED})[1] == []


@pytest.mark.unittest
class TestRoundTripAndAudit:
    @pytest.fixture()
    def stored(self, entry):
        store = Store()
        store.put_show(*_show(10, 'Hyouka', ['exact'], [12189]))
        store.put_anime(*mal_records(entry))
        return store

    def test_the_full_rows_survive_the_parquet_files(self, stored, tmp_path):
        before = stored.tables()
        before.write(str(tmp_path))
        assert Tables.read(str(tmp_path)).as_dict() == before.as_dict()

    def test_consistent_rows_pass_the_audit(self, stored):
        assert not any('raw_json' in p or 'fetched_at' in p or 'studios' in p for p in check_tables(stored.tables()))

    def test_a_column_that_disagrees_with_the_payload_is_found(self, stored):
        tables = stored.tables()
        tables.mal_anime[0]['score'] = 9.99
        tables.mal_anime[0]['title'] = 'Changed'
        problems = check_tables(tables)
        assert any('score 9.99' in p for p in problems) and any("title 'Changed'" in p for p in problems)

    def test_a_payload_that_is_not_json_is_found(self, stored):
        tables = stored.tables()
        tables.mal_anime[0]['raw_json'] = '{not json'
        tables.mal_episodes[0]['raw_json'] = '[]x'
        problems = check_tables(tables)
        assert sum('raw_json is not JSON' in p for p in problems) == 2

    def test_a_missing_or_malformed_sampling_time_is_found(self, stored):
        tables = stored.tables()
        tables.mal_anime[0]['fetched_at'] = None
        tables.mal_anime[0]['episodes_fetched_at'] = 'yesterday'
        tables.mal_episodes[0]['fetched_at'] = '2026-12-02'
        problems = check_tables(tables)
        assert sum('is not a UTC time' in p for p in problems) == 3

    def test_a_row_written_before_the_payload_was_kept_is_allowed_until_it_is_fetched_again(self, stored):
        tables = stored.tables()
        copy_row = copy.deepcopy(tables.mal_anime[0])
        copy_row.update(raw_json=None, fetched_at=None, episodes_fetched_at=None, score=None)
        tables.mal_anime[0] = copy_row
        assert not any('raw_json' in p or 'UTC time' in p for p in check_tables(tables))
