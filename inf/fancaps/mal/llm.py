"""Chat client for an OpenAI-compatible endpoint, the agent tool box, and answer parsing."""
import json
import re
import time
from typing import Callable, List, Optional, Set

import requests
from ditk import logging

from .config import LlmConfig
from .net import COUNTERS
from .sources import Sources

#: What an entry carries for the published tables; a model gets the compact fields only.
_PAYLOAD_KEYS = ('ep_list', 'raw', 'ep_raw', 'fetched_at', 'episodes_fetched_at')

#: Gateway outages last minutes; backing off for about ten minutes in total beats failing every show.
_ATTEMPTS = 10


class LlmClient:
    def __init__(self, config: LlmConfig):
        self.config = config
        self.models = list(config.models)

    def chat(self, model: str, messages: List[dict], tools: Optional[List[dict]] = None,
             max_tokens: int = 4000) -> dict:
        """One completion. Retries 5xx, malformed and empty replies with growing waits."""
        body = dict(model=model, messages=messages, max_tokens=max_tokens)
        if tools:
            body['tools'] = tools
        last = None
        for attempt in range(_ATTEMPTS):
            try:
                COUNTERS.bump('llm_calls')
                r = requests.post(f'{self.config.base_url}/chat/completions', json=body, timeout=240,
                                  headers={'Authorization': f'Bearer {self.config.api_key}'})
                if r.status_code == 200:
                    data = r.json()
                    if data.get('choices'):
                        usage = data.get('usage') or {}
                        COUNTERS.bump('llm_prompt_tokens', usage.get('prompt_tokens') or 0)
                        COUNTERS.bump('llm_completion_tokens', usage.get('completion_tokens') or 0)
                        return data
                    last = 'reply without choices'
                else:
                    last = f'http {r.status_code}'
            except (requests.RequestException, ValueError) as err:
                last = repr(err)[:200]
            COUNTERS.bump('llm_retry')
            wait = min(120, 4 * 2 ** attempt)
            logging.warning(f'LLM call failed ({attempt + 1}/{_ATTEMPTS}): {last}; retry in {wait}s')
            time.sleep(wait)
        raise RuntimeError(f'LLM call failed after {_ATTEMPTS} attempts: {last}')


def _tool(name: str, description: str, properties: dict, required: List[str]) -> dict:
    return {'type': 'function', 'function': {'name': name, 'description': description,
                                             'parameters': {'type': 'object', 'properties': properties,
                                                            'required': required}}}


class ToolBox:
    """The tools an agent may call. Every id a tool returns is recorded in ``seen`` so answers can later be
    checked against what the model was actually shown."""

    def __init__(self, sources: Sources):
        self.sources = sources

    def specs(self) -> List[dict]:
        text, integer = {'type': 'string'}, {'type': 'integer'}
        specs = [
            _tool('mal_search', 'Search MAL by title. Returns mal_id, titles, type, episodes, air dates.',
                  {'q': text}, ['q']),
            _tool('mal_detail', 'Full MAL entry by mal_id, with relations (prequel, sequel, side story, ...) '
                                'and the AniList country.', {'mal_id': integer}, ['mal_id']),
            _tool('mal_episodes', 'Episode titles of a MAL entry, to compare with fancaps episode titles.',
                  {'mal_id': integer}, ['mal_id']),
            _tool('anilist_search', 'Search AniList by title. Returns idMal, format, episodes, year, country.',
                  {'q': text}, ['q']),
        ]
        if self.sources.can_search:
            specs.append(_tool('web_search', 'General web search. Use sparingly.', {'q': text}, ['q']))
        specs.append(_tool('web_fetch', 'Fetch a web page as plain text (first 3500 characters).',
                           {'url': text}, ['url']))
        return specs

    def run(self, name: str, args: dict, seen: Set[int]) -> str:
        s = self.sources
        try:
            if name == 'mal_search':
                result = s.mal_search(str(args.get('q', '')))
            elif name == 'mal_detail':
                entry = s.mal_entry(int(args['mal_id']))
                result = {k: v for k, v in entry.items() if k not in _PAYLOAD_KEYS}
                if 'error' not in result:
                    al = s.anilist_by_mal(int(args['mal_id']))
                    result['anilist'] = al and dict(country=al['country'], format=al['format'],
                                                    episodes=al['episodes'], year=al['year'])
            elif name == 'mal_episodes':
                entry = s.mal_entry(int(args['mal_id']))
                result = entry if 'error' in entry else [dict(n=e['n'], title=e['title'])
                                                         for e in entry['ep_list'][:100]]
            elif name == 'anilist_search':
                result = s.anilist_search(str(args.get('q', '')))
            elif name == 'web_search':
                result = s.web_search(str(args.get('q', '')))
            elif name == 'web_fetch':
                result = s.web_fetch(str(args.get('url', '')))
            else:
                result = {'error': f'unknown tool {name}'}
        except Exception as err:  # a failing tool is data for the model, not a reason to stop the show
            result = {'error': repr(err)[:200]}
        text = json.dumps(result, ensure_ascii=False)
        seen.update(int(x) for x in re.findall(r'"(?:mal_id|idMal)": (\d+)', text))
        seen.update(int(x) for x in re.findall(r'myanimelist\.net/anime/(\d+)', text))
        return text[:6000]


def first_json(text: Optional[str]) -> Optional[dict]:
    """The first JSON object in a reply, ignoring any ``<think>`` block and prose around it."""
    text = re.sub(r'(?s)<think>.*?</think>', '', text or '')
    for m in re.finditer(r'\{', text):
        depth = 0
        for j in range(m.start(), len(text)):
            depth += {'{': 1, '}': -1}.get(text[j], 0)
            if depth == 0:
                try:
                    return json.loads(text[m.start():j + 1])
                except json.JSONDecodeError:
                    break
    return None


def run_tool_calls(toolbox: ToolBox, calls: List[dict], seen: Set[int],
                   on_call: Optional[Callable[[str, dict], None]] = None) -> List[dict]:
    """Execute the tool calls of one assistant turn, return the ``tool`` messages to append."""
    out = []
    for call in calls:
        name = call['function']['name']
        try:
            args = json.loads(call['function'].get('arguments') or '{}')
        except json.JSONDecodeError:
            args = {}
        if on_call:
            on_call(name, args)
        out.append({'role': 'tool', 'tool_call_id': call['id'], 'content': toolbox.run(name, args, seen)})
    return out
