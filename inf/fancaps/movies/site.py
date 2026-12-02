"""Read-only adapter for the movies section of fancaps.net.

The section is flatter than the anime one: a movie has no episodes, only one gallery.

``showList.php?<c>=1``
    All movies whose title starts with ``c`` (``0`` for digits), on one page.
``MovieImages.php?name=<slug>&movieid=<id>&page=N``
    The screenshots of a movie, 36 per page. A page number past the end is not an error: the site answers
    with the last page, so asking for a very large number gives both the page count (the active entry of
    the pager) and the size of the last page, which is the exact image count of the movie without reading
    the gallery.

The image ids share their number space with the anime section but name different files: the original of
image ``N`` is ``cdni.fancaps.net/file/fancaps-movieimages/N.jpg`` here and ``.../fancaps-animeimages/N.jpg``
there. A movie table therefore must never be merged with the anime table.
"""
import re
from typing import Dict, List, NamedTuple, Optional, Tuple
from urllib.parse import urljoin

from pyquery import PyQuery as pq

from inf.fancaps.client import Fetcher, Page, SiteError, Transport, with_page

BASE = 'https://fancaps.net/movies/'
CDN_URL = 'https://cdni.fancaps.net/file/fancaps-movieimages/{id}.jpg'
#: Screenshots per second the site's sampling is close to; only used to turn a count into a rough length.
SHOTS_PER_SECOND = 0.5
#: A page number nobody reaches; the site clamps it to the last page.
FAR_PAGE = 99999
MAX_MOVIE_PAGES = 600

_MOVIE_ID = re.compile(r'movieid=(\d+)')
_IMAGE_ID = re.compile(r'imageid=(\d+)')
_ACTIVE_PAGE = re.compile(r'<li class="active">\s*<a href="#">\s*(\d+)\s*</a>')


class Movie(NamedTuple):
    id: int
    title: str
    url: str


#: Images per gallery page.
PAGE_SIZE = 36


class Count(NamedTuple):
    """What the last page says: ``pages`` pages in all, ``last`` images on the last one."""
    pages: int
    last: int

    @property
    def images(self) -> int:
        """The image count this implies; :meth:`MovieClient.crawl` checks that the full pages really are full."""
        return (self.pages - 1) * PAGE_SIZE + self.last


class Crawled(NamedTuple):
    images: List[Tuple[int, str]]
    count: Count


def movie_fetcher(proxy: Optional[str] = None, retries: int = 8) -> Fetcher:
    """A fetcher whose pages are accepted without the anime section's ``Counting`` widget."""
    return Fetcher(Transport(proxy=proxy), retries=retries, mark='')


def parse_movie_list(page: Page) -> List[Movie]:
    """Movies of one ``showList.php`` page."""
    movies = []
    for a in pq(page.text)('h4 a').items():
        title, href = (a.text() or '').strip(), a.attr('href') or ''
        match = _MOVIE_ID.search(href)
        if title and 'MovieImages' in href and match:
            movies.append(Movie(int(match.group(1)), title, urljoin(page.url, href)))
    return movies


def parse_images(page: Page) -> List[Tuple[int, str]]:
    """``(image id, thumbnail url)`` of one gallery page, in page order."""
    images = []
    for item in pq(page.text)('div a > img').items():
        href = item.parent().attr('href') or ''
        match = _IMAGE_ID.search(href)
        if match and item.attr('src'):
            images.append((int(match.group(1)), urljoin(page.url, item.attr('src'))))
    return images


def parse_pages(page: Page) -> int:
    """The page number the pager marks active; 1 when the movie has a single page."""
    match = _ACTIVE_PAGE.search(page.text)
    return int(match.group(1)) if match else 1


def estimated_minutes(images: int) -> float:
    return images / SHOTS_PER_SECOND / 60.0


class MovieClient:
    """The site as the rest of the package sees it. Safe to call from many threads."""

    def __init__(self, fetcher: Optional[Fetcher] = None):
        self.fetcher = fetcher or movie_fetcher()

    def ensure_access(self, attempts: int = 12) -> str:
        last = None
        for _ in range(attempts):
            try:
                self.fetcher.get(f'{BASE}showList.php?a=1', must=('MovieImages',))
                return self.fetcher.transport.strategy
            except SiteError as err:
                last = err
                self.fetcher.transport.rotate(self.fetcher.transport.generation, 'warm-up failed')
        raise SiteError(f'The site cannot be reached: {last!r}')

    def movie_list(self) -> Dict[int, Movie]:
        """Every movie of the site: the 27 listing pages ``0`` and ``a`` to ``z``."""
        movies: Dict[int, Movie] = {}
        for char in '0abcdefghijklmnopqrstuvwxyz':
            page = self.fetcher.get(f'{BASE}showList.php?{char}=1', must=('MovieImages',))
            for movie in parse_movie_list(page):
                movies.setdefault(movie.id, movie)
        return movies

    def count(self, url: str) -> Count:
        """Pages and size of the last page of a movie, one request."""
        page = self.fetcher.get(with_page(url, FAR_PAGE), must=('post_title',))
        return Count(parse_pages(page), len(parse_images(page)))

    def crawl(self, url: str) -> Crawled:
        """Every ``(image id, thumbnail url)`` of a movie, in page order, with the page count it was read at.

        Raises :class:`SiteError` unless what was read adds up: the pages are all full except the last, no
        image repeats, and the gallery has not changed length while it was read. A half-read movie is never
        returned.
        """
        first = self.count(url)
        images: List[Tuple[int, str]] = []
        size = None
        for number in range(1, first.pages + 1):
            page = self.fetcher.get(with_page(url, number), must=('post_title',))
            got = parse_images(page)
            if number == 1:
                size = len(got)
                if first.pages > 1 and size != PAGE_SIZE:
                    raise SiteError(f'{url} page 1 holds {size} images, expected {PAGE_SIZE}')
            if number < first.pages and len(got) != size:
                raise SiteError(f'{url} page {number} holds {len(got)} images, page 1 holds {size}')
            if number == first.pages and (len(got) != first.last or not got):
                raise SiteError(f'{url} last page holds {len(got)} images, expected {first.last}')
            images.extend(got)
        if len({i for i, _ in images}) != len(images):
            raise SiteError(f'{url} lists an image more than once')
        if self.count(url) != first:
            raise SiteError(f'{url} changed while it was read')
        return Crawled(images, first)
