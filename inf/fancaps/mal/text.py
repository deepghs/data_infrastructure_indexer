"""Title normalisation and the reading of Fancaps episode labels."""
import difflib
import re
from typing import Dict, List, Optional

_SEASON_RE = re.compile(r'\s*(:|-)?\s*(season\s*\d+|\d+(st|nd|rd|th)\s+season|second season|third season|'
                        r'final season|part\s*\d+|cour\s*\d+|\b(ii|iii|iv|v|vi)\b)\s*$', re.I)


def normalize(text: Optional[str]) -> str:
    text = (text or '').lower().replace('&', ' and ')
    text = re.sub(r'[^0-9a-z぀-ヿ一-鿿]+', ' ', text)
    return ' '.join(text.split())


def similarity(a: Optional[str], b: Optional[str]) -> float:
    a, b = normalize(a), normalize(b)
    return difflib.SequenceMatcher(None, a, b).ratio() if a and b else 0.0


def all_titles(entry: dict) -> List[str]:
    """Every title a MAL entry is known by."""
    return [t for t in [entry.get('title'), entry.get('english'), entry.get('japanese')]
            + list(entry.get('synonyms') or []) if t]


def base_title(title: str) -> str:
    """The title without a trailing year or season marker, to find the first season of a franchise."""
    title = re.sub(r'\s*\((19|20)\d\d\)\s*$', '', title)
    return _SEASON_RE.sub('', title).strip() or title


def strip_year(title: str) -> str:
    """The title without a trailing ``(YYYY)`` tag."""
    return re.sub(r'\s*\((?:19|20)\d\d\)\s*$', '', title or '').strip() or (title or '')


_MARKERS = re.compile(r'\b(season\s*\d+|s\d+|\d+(?:st|nd|rd|th)\s+season|part\s*\d+|cour\s*\d+|'
                      r'ii|iii|iv|v|vi|vii|viii|ix|x|\d+)\b', re.I)


def season_markers(title: str) -> List[str]:
    """The sequel markers of a title (season and part numbers, roman numerals, bare numbers), normalised.

    Two titles that differ only in these ('Record of Ragnarok II' and '... III') are different works.
    """
    found = []
    for m in _MARKERS.finditer(strip_year(title or '')):
        token = re.sub(r'\s+', '', m.group(1).lower())
        token = re.sub(r'^(season|s|part|cour)', r'\1', token)
        token = re.sub(r'^(\d+)(st|nd|rd|th)season$', r'season\1', token)
        token = re.sub(r'^s(\d+)$', r'season\1', token)
        token = re.sub(r'^season0*(\d+)$', r'season\1', token)
        found.append(token)
    return found


def title_year(title: str) -> Optional[int]:
    m = re.search(r'\(((?:19|20)\d\d)\)\s*$', title)
    return int(m.group(1)) if m else None


def exact_title(title: str, entry: dict) -> bool:
    """Primary or English title equal to ``title`` with punctuation kept ('Rabbit??' is not 'Rabbit?').

    Synonyms are ignored because sequels often list the base title among them.
    """

    def canon(s):
        s = (s or '').casefold().replace('’', "'").replace('‘', "'").replace('“', '"')
        return ' '.join(s.replace('”', '"').split())

    return any(canon(title) == canon(x) for x in (entry.get('title'), entry.get('english')) if x)


def parse_duration(text: Optional[str]) -> Optional[int]:
    """MAL duration text ('24 min per ep', '1 hr 15 min', '2 min 30 sec') in seconds, None when unknown."""
    if not text or 'unknown' in text.lower():
        return None
    total = 0
    for num, unit in re.findall(r'(\d+)\s*(hr|min|sec)', text):
        total += int(num) * {'hr': 3600, 'min': 60, 'sec': 1}[unit]
    return total or None


def parse_label(title: str) -> Dict:
    """Read a Fancaps episode title.

    ``kind`` is ``num`` ('Episode 12' or 'Episode 12: Name'), ``merged`` ('Episode 1 & 2'), ``frac``
    ('Episode 10.5: Name'), ``special`` (OVA, Special, Extra, ...) or ``other``. ``nums`` are the episode
    numbers named, ``text`` the part after the number.
    """
    t = (title or '').strip()
    m = re.match(r'^Episode\s+(\d+)\s*(?:&|-|and)\s*(\d+)\b(.*)$', t, re.I)
    if m and int(m.group(2)) > int(m.group(1)):
        return dict(kind='merged', nums=list(range(int(m.group(1)), int(m.group(2)) + 1)), text=m.group(3))
    m = re.match(r'^Episode\s+(\d+)\.(\d+)\s*[:\-]?\s*(.*)$', t, re.I)
    if m:
        return dict(kind='frac', nums=[float(f'{m.group(1)}.{m.group(2)}')], text=m.group(3))
    m = re.match(r'^Episode\s+0*(\d+)\s*(?:[:\-]\s*(.*))?$', t, re.I)
    if m:
        return dict(kind='num', nums=[int(m.group(1))], text=(m.group(2) or '').strip())
    if re.search(r'\b(OVA|OAD|Special|Extra|Movie|Recap|Ending|Prologue|Epilogue)\b', t, re.I):
        return dict(kind='special', nums=[], text=t)
    return dict(kind='other', nums=[], text=t)
