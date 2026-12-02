import datetime

import pyarrow as pa
import pytest

from inf.fancaps.client import Page, SiteError
from inf.fancaps.movies import ledger as L
from inf.fancaps.movies import site as S
from inf.fancaps.movies import table as T

LIST_HTML = '''<html><body><div class="single_post_content">
<div class="row"><h4><a href="https://fancaps.net/movies/MovieImages.php?name=Spirited_Away&movieid=226">
Spirited Away</a></h4></div>
<div class="row"><h4><a href="MovieImages.php?name=Ne_Zha_2019&movieid=1967">Ne Zha (2019)</a></h4></div>
<div class="row"><h4><a href="/movies/other.php">Not a movie</a></h4></div></div></body></html>'''


def gallery(ids, active=1, pages=None):
    items = ''.join(f'<div><a href="Image.php?imageid={i}"><img src="https://mvt.fancaps.net/{i}.jpg"></a></div>'
                    for i in ids)
    pager = ''
    if pages:
        pager = '<ul class="pagination">' + ''.join(
            f'<li class="active"><a href="#">{n}</a></li>' if n == active else
            f'<li><a href="MovieImages.php?movieid=1&page={n}">{n}</a></li>' for n in range(1, pages + 1)) + '</ul>'
    return f'<html><body><h2 class="post_title">Images from X</h2>{items}{pager}</body></html>'


@pytest.mark.unittest
class TestSite:
    def test_parse_list(self):
        movies = S.parse_movie_list(Page(LIST_HTML, 'https://fancaps.net/movies/showList.php?s=1'))
        assert movies == [
            S.Movie(226, 'Spirited Away', 'https://fancaps.net/movies/MovieImages.php?name=Spirited_Away&movieid=226'),
            S.Movie(1967, 'Ne Zha (2019)', 'https://fancaps.net/movies/MovieImages.php?name=Ne_Zha_2019&movieid=1967')]

    def test_parse_images_and_pages(self):
        page = Page(gallery([5, 6, 7], active=3, pages=4), 'https://fancaps.net/movies/MovieImages.php?movieid=1')
        assert S.parse_images(page) == [(5, 'https://mvt.fancaps.net/5.jpg'), (6, 'https://mvt.fancaps.net/6.jpg'),
                                        (7, 'https://mvt.fancaps.net/7.jpg')]
        assert S.parse_pages(page) == 4 - 1  # the active entry is the clamped last page
        assert S.parse_pages(Page(gallery([1]), 'x')) == 1

    def test_count_images(self):
        assert S.Count(3, 10).images == 2 * S.PAGE_SIZE + 10
        assert S.Count(1, 7).images == 7


class FakeFetcher:
    def __init__(self, galleries):
        self.galleries = galleries  # url -> list of pages (lists of ids)
        self.requests = 0
        self.mutate = None

    def get(self, url, must=()):
        self.requests += 1
        base, _, number = url.rpartition('&page=')
        pages = self.galleries[base]
        n = min(int(number), len(pages))
        return Page(gallery(pages[n - 1], active=n, pages=len(pages)), base)


def make_client(galleries):
    client = S.MovieClient(FakeFetcher(galleries))
    return client


@pytest.mark.unittest
class TestCrawl:
    URL = 'https://fancaps.net/movies/MovieImages.php?name=a&movieid=1'

    def pages(self, sizes):
        n, out = 1000, []
        for size in sizes:
            out.append(list(range(n, n + size)))
            n += size
        return out

    def test_crawl_reads_every_page(self):
        client = make_client({self.URL: self.pages([36, 36, 5])})
        crawled = client.crawl(self.URL)
        assert [i for i, _ in crawled.images] == list(range(1000, 1077))
        assert crawled.count == S.Count(3, 5) and crawled.count.images == 77

    def test_single_page(self):
        client = make_client({self.URL: self.pages([12])})
        assert len(client.crawl(self.URL).images) == 12

    def test_short_middle_page_is_refused(self):
        client = make_client({self.URL: self.pages([36, 30, 5])})
        with pytest.raises(SiteError, match='page 2'):
            client.crawl(self.URL)

    def test_repeated_image_is_refused(self):
        pages = self.pages([36, 5])
        pages[1][0] = pages[0][0]
        with pytest.raises(SiteError, match='more than once'):
            make_client({self.URL: pages}).crawl(self.URL)

    def test_gallery_that_changes_is_refused(self):
        client = make_client({self.URL: self.pages([36, 5])})
        calls = {'n': 0}
        original = client.fetcher.get

        def get(url, must=()):
            if url.endswith('&page=99999'):
                calls['n'] += 1
                if calls['n'] == 2:  # the closing count sees one page more
                    client.fetcher.galleries[self.URL].append(list(range(5000, 5003)))
            return original(url, must)

        client.fetcher.get = get
        with pytest.raises(SiteError, match='changed while'):
            client.crawl(self.URL)


def rows(movie_id, ids):
    movie = S.Movie(movie_id, f'Movie {movie_id}', f'https://fancaps.net/movies/MovieImages.php?movieid={movie_id}')
    return T.movie_rows(movie, [(i, f'https://mvt.fancaps.net/{i}.jpg') for i in ids])


@pytest.mark.unittest
class TestTable:
    def test_rows_layout(self):
        t = rows(7, [3, 1])
        assert t.schema.equals(T.SCHEMA)
        assert t['url'].to_pylist()[0] == 'https://cdni.fancaps.net/file/fancaps-movieimages/3.jpg'

    def test_replace_sorts_and_replaces(self):
        table = T.replace_movies(T.empty_table(), [rows(1, [10, 12]), rows(2, [11])], [])
        assert table['id'].to_pylist() == [12, 11, 10]
        table = T.replace_movies(table, [rows(1, [20, 10])], [1])
        assert table['id'].to_pylist() == [20, 11, 10]
        assert T.row_counts(table) == {1: 2, 2: 1}
        table = T.replace_movies(table, [], [2])
        assert T.row_counts(table) == {1: 2}

    def test_image_held_by_another_movie_is_dropped(self):
        table = T.replace_movies(T.empty_table(), [rows(1, [10, 11])], [])
        table = T.replace_movies(table, [rows(2, [11, 12])], [])
        assert T.row_counts(table) == {1: 2, 2: 1}

    def test_write_and_check(self, tmp_path):
        path = str(tmp_path / 't.parquet')
        table = T.replace_movies(T.empty_table(), [rows(1, [10, 12]), rows(2, [11])], [])
        T.write_table(table, path)
        T.check_table(path, {1: 2, 2: 1})
        with pytest.raises(ValueError, match='row counts'):
            T.check_table(path, {1: 2, 2: 2})
        T.write_table(pa.concat_tables([table, table]), path)
        with pytest.raises(ValueError, match='descending'):
            T.check_table(path, {1: 4, 2: 2})


def stamp(days_ago):
    then = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=days_ago)
    return then.strftime(L.TIME_FORMAT)


def entry(verdict, days_ago, title='Foo (2020)', **extra):
    e = dict(title=title, verdict=verdict, reason='x', input_hash=L.input_hash(title),
             pipeline_version=L.PIPELINE_VERSION, checked_at=stamp(days_ago),
             mal_ids=[1] if verdict == 'include' else [])
    e.update(extra)
    return e


@pytest.mark.unittest
class TestLedger:
    def check(self, prev, title='Foo (2020)', year=2020, this_year=2026):
        return L.recheck_reason(prev, L.input_hash(title), year, this_year, 6.5, 90)

    def test_new_and_renamed(self):
        assert self.check(None) == 'new'
        assert self.check(entry('skip', 1), title='Foo 2 (2020)') == 'renamed'

    def test_pipeline_version(self):
        assert self.check(entry('include', 1, pipeline_version=0)) == 'new pipeline version'

    def test_pending_is_rechecked_weekly(self):
        assert self.check(entry('pending', 3)) is None
        assert 'pending' in self.check(entry('pending', 7))

    def test_recent_skip_is_rechecked_weekly_old_skip_quarterly(self):
        assert self.check(entry('skip', 8), year=None) is None  # no year: an old movie
        assert 'recent' in self.check(entry('skip', 8), year=2025)
        assert self.check(entry('skip', 8), year=2010) is None
        assert 'skip verdict' in self.check(entry('skip', 91), year=2010)

    def test_include_is_trusted_for_long(self):
        assert self.check(entry('include', 60)) is None
        assert 'include verdict' in self.check(entry('include', 91))

    def test_probe_due(self):
        assert L.probe_due(entry('include', 1, rows=0), 7)
        assert not L.probe_due(entry('include', 1, rows=5, probed_at=stamp(1)), 7)
        assert L.probe_due(entry('include', 1, rows=5, probed_at=stamp(8)), 7)
        assert not L.probe_due(entry('skip', 100), 7)

    def test_length_class_and_summary(self):
        assert [L.length_class(x) for x in (None, 0.5, 1.0, 2.0)] == [None, 'short', 'ok', 'long']
        s = L.summarize({'1': entry('include', 1, rows=4, ratio=1.0), '2': entry('skip', 1, reason='no_similar_title'),
                         '3': entry('pending', 1, reason='guard: x')})
        assert s['verdicts'] == {'include': 1, 'skip': 1, 'pending': 1} and s['rows'] == 4
        assert s['reasons']['pending:guard'] == 1
