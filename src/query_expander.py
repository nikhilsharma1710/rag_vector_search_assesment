from __future__ import annotations

from typing import Callable


EXPANSION_PROMPT = """\
You are helping a semantic search engine retrieve relevant technical passages.
Rewrite the user query as a descriptive statement that includes synonyms and
related technical terms. Keep it under 60 words. Output only the rewritten
query - no preamble, no quotes, no explanation.

User query: {query}
Rewritten:"""


class QueryExpander:
    def __init__(self, generate_fn: Callable[[str], str]):
        self._generate = generate_fn

    def expand(self, query: str) -> str:
        out = self._generate(EXPANSION_PROMPT.format(query=query)).strip()
        # if the model returns something shorter than half the input, treat
        # it as a degenerate response and fall back. learned this the hard
        # way - gemini occasionally echoes the prompt header alone.
        if not out or len(out) < len(query) // 2:
            return query
        return out
