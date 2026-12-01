"""Guards for every URL this job takes from outside data (the MAL mirror, the Fancaps index, and pages a model
chose to open), and for every body it reads from one.

Three things can go wrong with such a URL: it points at the machine's own network (a model steered by a
poisoned page asks for a cloud metadata address), it serves far more than expected, or it ends up in a
markdown or HTML attribute of a published page and breaks out of it.
"""
import ipaddress
import re
import socket
from typing import Iterable, Optional
from urllib.parse import quote, urlparse

import requests

MAL_HOSTS = ('myanimelist.net', 'www.myanimelist.net')
MAL_CDN_HOSTS = ('cdn.myanimelist.net',)
MAX_PAGE_BYTES = 1 << 20
MAX_COVER_BYTES = 3 << 20
MAX_COVER_PIXELS = 16_000_000
_TEXT_TYPES = ('text/', 'application/xhtml', 'application/json', 'application/xml')


def is_http_url(url: Optional[str]) -> bool:
    if not isinstance(url, str):
        return False
    parsed = urlparse(url)
    return parsed.scheme in ('http', 'https') and bool(parsed.hostname)


def host_in(url: Optional[str], hosts: Iterable[str]) -> bool:
    return is_http_url(url) and urlparse(url).hostname.lower() in set(hosts)


def public_host(url: str) -> bool:
    """True when ``url`` is http(s) and every address its host resolves to is a public one."""
    if not is_http_url(url):
        return False
    parsed = urlparse(url)
    try:
        infos = socket.getaddrinfo(parsed.hostname, parsed.port or (443 if parsed.scheme == 'https' else 80),
                                   proto=socket.IPPROTO_TCP)
    except (socket.gaierror, UnicodeError, ValueError):
        return False
    for info in infos:
        ip = ipaddress.ip_address(info[4][0].split('%')[0])
        ip = getattr(ip, 'ipv4_mapped', None) or ip
        if not ip.is_global:
            return False
    return bool(infos)


def safe_link_target(url: Optional[str]) -> Optional[str]:
    """``url`` made safe to put inside ``[text](...)`` or ``href="..."``, or None when it is not an http(s) URL.

    Characters that end a markdown destination or an HTML attribute are percent-encoded, existing percent
    escapes are kept.
    """
    if not is_http_url(url) or re.search(r'[\x00-\x1f\x7f]', url):
        return None
    return quote(url, safe="!#$%&'*+,-./:;=?@[]_~")


def read_limited(response: requests.Response, limit: int) -> Optional[bytes]:
    """The body of a streamed response, or None when it is longer than ``limit`` bytes."""
    declared = response.headers.get('Content-Length')
    if declared and declared.isdigit() and int(declared) > limit:
        return None
    chunks, size = [], 0
    for chunk in response.iter_content(chunk_size=1 << 16):
        size += len(chunk)
        if size > limit:
            return None
        chunks.append(chunk)
    return b''.join(chunks)


def is_text_response(response: requests.Response) -> bool:
    return (response.headers.get('Content-Type') or '').lower().startswith(_TEXT_TYPES)
