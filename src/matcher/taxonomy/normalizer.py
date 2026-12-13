"""Deterministic skill extraction and canonical normalization."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

DEFAULT_TAXONOMY_PATH = Path(__file__).resolve().parents[3] / "data" / "taxonomy.json"

# Protect technical punctuation skills (C++, C#, .NET, Node.js) while blocking
# partial-word false positives ("Go" inside "Google", "R" inside "React", "py" inside "app.py").
# Allow a trailing period only when it acts as sentence punctuation (not followed by an identifier char).
_LEFT_BOUNDARY = r"(?<![A-Za-z0-9_+#.])"
_RIGHT_BOUNDARY = r"(?![A-Za-z0-9_+#]|\.[A-Za-z0-9_+#])"


def load_taxonomy(taxonomy_path: Path | str = DEFAULT_TAXONOMY_PATH) -> dict[str, list[str]]:
    """Load canonical-to-aliases taxonomy mapping from JSON."""
    path = Path(taxonomy_path)
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Taxonomy JSON at {path} must be an object mapping skill -> aliases.")
    return {
        str(canonical).strip().lower(): [str(alias) for alias in aliases]
        for canonical, aliases in data.items()
    }


def _compile_alias_pattern(alias: str) -> re.Pattern[str]:
    parts = [re.escape(part) for part in alias.strip().split()]
    body = r"\s+".join(parts)
    return re.compile(f"{_LEFT_BOUNDARY}{body}{_RIGHT_BOUNDARY}", re.IGNORECASE)


class SkillNormalizer:
    """Extracts and normalizes messy skill mentions using a canonical taxonomy."""

    def __init__(self, taxonomy: dict[str, list[str]]) -> None:
        self.taxonomy = taxonomy
        entries: list[tuple[str, str, re.Pattern[str]]] = []
        for canonical, aliases in taxonomy.items():
            norm_canonical = canonical.strip().lower()
            candidates = list(aliases) if aliases else [norm_canonical]
            if norm_canonical not in {a.strip().lower() for a in candidates}:
                candidates.append(norm_canonical)
            for alias in candidates:
                cleaned = alias.strip()
                if cleaned:
                    entries.append((cleaned.lower(), norm_canonical, _compile_alias_pattern(cleaned)))

        # Match longest aliases first so multi-token skills ("React Native", "ASP.NET Core")
        # take precedence over shorter substrings ("React", ".NET").
        entries.sort(key=lambda item: (-len(item[0]), item[0], item[1]))
        self._compiled: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
            (canonical, pattern) for _, canonical, pattern in entries
        )

    def extract_skills(self, text: str) -> dict[str, list[str]]:
        """Return unique sorted canonical_skills and deduplicated raw matched_aliases."""
        if text is None:
            return {"canonical_skills": [], "matched_aliases": []}
        if not isinstance(text, str):
            raise TypeError(f"Expected text to be str, got {type(text).__name__}.")
        if not text.strip():
            return {"canonical_skills": [], "matched_aliases": []}

        occupied_spans: list[tuple[int, int]] = []
        hits: list[tuple[int, str, str]] = []

        for canonical, pattern in self._compiled:
            for match in pattern.finditer(text):
                start, end = match.span()
                if any(start < occ_end and occ_start < end for occ_start, occ_end in occupied_spans):
                    continue
                occupied_spans.append((start, end))
                hits.append((start, canonical, match.group(0)))

        hits.sort(key=lambda h: h[0])
        canonical_skills = sorted({canonical for _, canonical, _ in hits})
        matched_aliases = list(dict.fromkeys(raw for _, _, raw in hits))
        return {
            "canonical_skills": canonical_skills,
            "matched_aliases": matched_aliases,
        }


@lru_cache(maxsize=4)
def get_default_normalizer(taxonomy_path: str | None = None) -> SkillNormalizer:
    """Return a cached SkillNormalizer loaded from disk."""
    path = Path(taxonomy_path) if taxonomy_path is not None else DEFAULT_TAXONOMY_PATH
    return SkillNormalizer(load_taxonomy(path))


def extract_skills(
    text: str,
    taxonomy: dict[str, list[str]] | None = None,
) -> dict[str, list[str]]:
    """Extract unique sorted canonical_skills and raw matched_aliases from text."""
    normalizer = SkillNormalizer(taxonomy) if taxonomy is not None else get_default_normalizer()
    return normalizer.extract_skills(text)
