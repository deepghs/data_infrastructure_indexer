"""MAL data (through a Jikan-compatible mirror), AniList cross-checks, web search and page fetch.

Jikan's public API was shut down on 2026-10-01; the mirror used here answers the same ``/anime`` routes with
the same field names. Its address can be overridden with ``MALMATCH_MAL_API``.
"""
import datetime
import html
import os
import re
from typing import Dict, List, Optional
from urllib.parse import urljoin

from .config import LlmConfig
from .net import COUNTERS, RateLimiter, SingleFlightCache, USER_AGENT, request
from .safety import (MAL_HOSTS, MAX_PAGE_BYTES, host_in, is_text_response, public_host, public_only_session,
                     read_limited, session_for)
from .text import parse_duration

MAL_API = os.environ.get('MALMATCH_MAL_API', 'https://api.tenrai.org/v1').rstrip('/')
ANILIST_API = 'https://graphql.anilist.co'
_AL_FIELDS = 'id idMal format episodes seasonYear countryOfOrigin title{romaji english native} synonyms'
_MAX_EPISODE_PAGES = 30


def utc_now() -> str:
    """The sampling time written beside everything fetched from the mirror."""
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def _mal_url(url: Optional[str], mal_id: int) -> str:
    """The mirror's link to the entry when it really points to MyAnimeList, else the canonical one."""
    return url if host_in(url, MAL_HOSTS) else f'https://myanimelist.net/anime/{mal_id}'


def compact(x: dict) -> dict:
    """The part of a Jikan anime object this job uses."""
    aired = x.get('aired') or {}
    images = ((x.get('images') or {}).get('jpg')) or {}
    return dict(
        mal_id=x['mal_id'], url=_mal_url(x.get('url'), x['mal_id']), title=x.get('title'),
        english=x.get('title_english'),
        japanese=x.get('title_japanese'), synonyms=(x.get('title_synonyms') or [])[:4], type=x.get('type'),
        episodes=x.get('episodes'), status=x.get('status'),
        aired_from=(aired.get('from') or '')[:10], aired_to=(aired.get('to') or '')[:10],
        year=x.get('year'), season=x.get('season'),
        duration_sec=parse_duration(x.get('duration')), cover_url=images.get('image_url'),
    )


class Sources:
    """All outside data the matching reads, with per-run caches and polite rate limits."""

    def __init__(self, llm: Optional[LlmConfig] = None, mal_rate: Optional[float] = None):
        self._llm = llm
        # 2 req/s held up against the mirror in every trial; bursts above it start returning 429
        self._mal_limiter = RateLimiter(mal_rate or float(os.environ.get('MALMATCH_MAL_RATE', '2.0')))
        # AniList answers 429 well below its documented 90/min from a single address
        self._al_limiter = RateLimiter(0.5)
        self._search_limiter = RateLimiter(3.0)
        self._web_limiter = RateLimiter(4.0)
        self._cache = SingleFlightCache()
        self._fetch_session = public_only_session()

    # --- MAL ---------------------------------------------------------------------------------------
    def mal_search(self, q: str, limit: int = 8) -> List[dict]:
        def compute():
            COUNTERS.bump('mal_requests')
            r = request('GET', f'{MAL_API}/anime', self._mal_limiter, params={'q': q[:100], 'limit': limit})
            if r.status_code != 200:
                raise RuntimeError(f'MAL search http {r.status_code}')
            return [compact(x) for x in r.json().get('data') or []]

        return self._cache.get(('search', q.lower(), limit), compute)

    def mal_entry(self, mal_id: int) -> dict:
        """One MAL entry with relations and the full episode list; ``{'error': ...}`` when unreachable.

        Failures are not cached: a transient outage must not turn into an answer for the whole run.
        """
        key = ('entry', int(mal_id))
        value = self._cache.get(key, lambda: self._fetch_entry(int(mal_id)))
        if 'error' in value:
            self._cache.discard(key)
        return value

    def _fetch_entry(self, mal_id: int) -> dict:
        try:
            COUNTERS.bump('mal_requests')
            r = request('GET', f'{MAL_API}/anime/{mal_id}/full', self._mal_limiter)
            if r.status_code != 200:
                return {'error': f'http {r.status_code}', 'mal_id': mal_id}
            x = r.json().get('data') or {}
            entry = compact(x)
            # the complete payload and when it was sampled, for the published tables; the compact keys above are
            # what the matching reads
            entry['raw'], entry['fetched_at'] = x, utc_now()
            entry['relations'] = [
                dict(relation=g['relation'], entries=[dict(mal_id=e['mal_id'], name=e['name'])
                                                      for e in g['entry'] if e.get('type') == 'anime'])
                for g in x.get('relations') or []]
            entry['relations'] = [g for g in entry['relations'] if g['entries']]
            if entry.get('type') == 'Movie':  # the mirror has no episode list for a film
                entry.update(ep_list=[], ep_raw=[], episodes_fetched_at=None)
            else:
                entry['ep_list'], entry['ep_raw'] = self._fetch_episodes(mal_id)
                entry['episodes_fetched_at'] = utc_now()
            return entry
        except RuntimeError as err:
            return {'error': str(err)[:200], 'mal_id': mal_id}

    def _fetch_episodes(self, mal_id: int) -> tuple:
        """``(compact episodes for the matching, the raw episode objects)``."""
        episodes, raw, page = [], [], 1
        while page <= _MAX_EPISODE_PAGES:
            COUNTERS.bump('mal_requests')
            r = request('GET', f'{MAL_API}/anime/{mal_id}/episodes', self._mal_limiter, params={'page': page})
            if r.status_code != 200:
                raise RuntimeError(f'episode list http {r.status_code}')
            body = r.json()
            raw += [e for e in body.get('data') or [] if e.get('mal_id') is not None]
            episodes += [dict(n=e['mal_id'], title=e.get('title'), title_japanese=e.get('title_japanese'),
                              recap=bool(e.get('recap')), filler=bool(e.get('filler')),
                              aired=(e.get('aired') or '')[:10], duration=e.get('duration'),
                              url=e.get('url') if host_in(e.get('url'), MAL_HOSTS) else None)
                         for e in body.get('data') or []]
            if not (body.get('pagination') or {}).get('has_next_page'):
                break
            page += 1
        return episodes, raw

    # --- AniList -----------------------------------------------------------------------------------
    def _anilist(self, query: str, variables: dict) -> dict:
        COUNTERS.bump('anilist_requests')
        r = request('POST', ANILIST_API, self._al_limiter, json={'query': query, 'variables': variables})
        if r.status_code != 200:
            raise RuntimeError(f'AniList http {r.status_code}')
        return r.json().get('data') or {}

    @staticmethod
    def _al_compact(m: dict) -> dict:
        t = m.get('title') or {}
        return dict(anilist_id=m['id'], idMal=m.get('idMal'), format=m.get('format'), episodes=m.get('episodes'),
                    year=m.get('seasonYear'), country=m.get('countryOfOrigin'), romaji=t.get('romaji'),
                    english=t.get('english'), native=t.get('native'), synonyms=(m.get('synonyms') or [])[:3])

    def anilist_search(self, q: str) -> List[dict]:
        def compute():
            data = self._anilist('query($s:String){Page(perPage:6){media(search:$s,type:ANIME){%s}}}' % _AL_FIELDS,
                                 {'s': q[:100]})
            return [self._al_compact(m) for m in (data.get('Page') or {}).get('media') or []]

        return self._cache.get(('al_search', q.lower()), compute)

    def anilist_by_mal(self, mal_id: int) -> Optional[dict]:
        def compute():
            data = self._anilist('query($i:Int){Media(idMal:$i,type:ANIME){%s}}' % _AL_FIELDS, {'i': int(mal_id)})
            m = data.get('Media')
            return self._al_compact(m) if m else None

        return self._cache.get(('al_mal', int(mal_id)), compute)

    # --- web ---------------------------------------------------------------------------------------
    @property
    def can_search(self) -> bool:
        return bool(self._llm and self._llm.search_url)

    def web_search(self, q: str) -> List[dict]:
        if not self.can_search:
            return [{'error': 'web search is not configured'}]
        COUNTERS.bump('web_searches')
        headers = {'Authorization': f'Bearer {self._llm.search_key}'} if self._llm.search_key else {}
        r = request('POST', self._llm.search_url, self._search_limiter, tries=4, headers=headers,
                    json={'query': q[:128], 'count': 6, 'need_content': False})
        if r.status_code != 200:
            return [{'error': f'http {r.status_code}'}]
        return [dict(title=x.get('title'), url=x.get('url'), summary=(x.get('summary') or '')[:500])
                for x in r.json().get('results') or []]

    def web_fetch(self, url: str) -> Dict:
        """Plain text of a public web page. The address comes from a model that may have been steered by a
        poisoned page, so it must be public (checked again at every redirect), the body is capped and only
        text types are read."""
        COUNTERS.bump('web_fetches')
        current = url
        try:
            for _ in range(4):
                if not public_host(current):
                    return {'error': 'refused: not a public http(s) address'}
                r = request('GET', current, self._web_limiter, tries=2, timeout=25, stream=True,
                            allow_redirects=False, headers={'User-Agent': USER_AGENT},
                            session=session_for(current, self._fetch_session))
                if r.status_code in (301, 302, 303, 307, 308) and r.headers.get('Location'):
                    current = urljoin(current, r.headers['Location'])
                    r.close()
                    continue
                break
            else:
                return {'error': 'too many redirects'}
            with r:
                if r.status_code != 200:
                    return {'error': f'http {r.status_code}'}
                if not is_text_response(r):
                    return {'error': 'refused: not a text page'}
                body = read_limited(r, MAX_PAGE_BYTES)
                if body is None:
                    return {'error': f'refused: longer than {MAX_PAGE_BYTES} bytes'}
        except RuntimeError as err:
            return {'error': str(err)[:200]}
        page = body.decode(r.encoding or 'utf-8', errors='replace')
        text = re.sub(r'(?is)<(script|style|noscript)[^>]*>.*?</\1>', ' ', page)
        text = re.sub(r'(?s)<[^>]+>', ' ', text)
        return {'url': url, 'text': re.sub(r'\s+', ' ', html.unescape(text)).strip()[:3500]}
