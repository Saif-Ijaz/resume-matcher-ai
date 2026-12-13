"""Skill taxonomy and normalization module (Week 2)."""

from matcher.taxonomy.normalizer import (
    DEFAULT_TAXONOMY_PATH,
    SkillNormalizer,
    extract_skills,
    get_default_normalizer,
    load_taxonomy,
)

__all__ = [
    "DEFAULT_TAXONOMY_PATH",
    "SkillNormalizer",
    "extract_skills",
    "get_default_normalizer",
    "load_taxonomy",
]
