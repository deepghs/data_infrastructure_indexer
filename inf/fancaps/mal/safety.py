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
from requests.adapters import HTTPAdapter
from requests.utils import get_environ_proxies, select_proxy
from urllib3.connection import HTTPConnection, HTTPSConnection
from urllib3.connectionpool import HTTPConnectionPool, HTTPSConnectionPool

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


def pin_public_address(host: str, port: int) -> str:
    """Resolve ``host`` once and return a public address to connect to; ``OSError`` when it has none.

    Checking a name and connecting to it are two lookups, and a hostile DNS server can answer differently the
    second time (DNS rebinding). Connecting to the address returned here removes the second lookup.
    """
    infos = socket.getaddrinfo(host.strip('[]'), port, socket.AF_UNSPEC, socket.SOCK_STREAM)
    for info in infos:
        ip = ipaddress.ip_address(info[4][0].split('%')[0])
        if (getattr(ip, 'ipv4_mapped', None) or ip).is_global:
            return info[4][0]
    raise OSError(f'refused: {host} resolves only to non-public addresses')


class _PinnedConnection:
    """Mixin for urllib3 connections: connect to the vetted address, keep the host name for TLS."""

    def _new_conn(self):
        host = getattr(self, '_dns_host', None) or self.host
        self._dns_host = pin_public_address(host, self.port)
        return super()._new_conn()


class _PinnedHTTP(_PinnedConnection, HTTPConnection):
    pass


class _PinnedHTTPS(_PinnedConnection, HTTPSConnection):
    pass


class _PinnedHTTPPool(HTTPConnectionPool):
    ConnectionCls = _PinnedHTTP


class _PinnedHTTPSPool(HTTPSConnectionPool):
    ConnectionCls = _PinnedHTTPS


class _PublicOnlyAdapter(HTTPAdapter):
    def init_poolmanager(self, *args, **kwargs):
        super().init_poolmanager(*args, **kwargs)
        self.poolmanager.pool_classes_by_scheme = {'http': _PinnedHTTPPool, 'https': _PinnedHTTPSPool}


def public_only_session() -> requests.Session:
    """A session that can only connect to public addresses, whatever DNS answers when it connects."""
    session = requests.Session()
    session.trust_env = False
    adapter = _PublicOnlyAdapter()
    session.mount('http://', adapter)
    session.mount('https://', adapter)
    return session


def session_for(url: str, pinned: requests.Session) -> Optional[requests.Session]:
    """The pinned session, or None (the default one) when a proxy is configured for ``url``: the connection then
    goes to the proxy, which resolves the name itself, so the address cannot be pinned and only the lookup done
    by :func:`public_host` before the request protects."""
    # not "is the proxy table empty": a bare NO_PROXY makes it non-empty while no proxy applies to the url
    return None if select_proxy(url, get_environ_proxies(url)) else pinned
