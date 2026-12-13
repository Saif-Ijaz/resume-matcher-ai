"""Unit tests for canonical skill taxonomy and regex boundary normalizer."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from matcher.taxonomy import extract_skills, load_taxonomy  # noqa: E402


def test_taxonomy_meets_minimum_scale_and_starter_entries() -> None:
    taxonomy = load_taxonomy()
    total_aliases = sum(len(aliases) for aliases in taxonomy.values())
    assert len(taxonomy) >= 60
    assert total_aliases >= 80
    for key in ("python", "nodejs", "scikit-learn", "cpp", "go"):
        assert key in taxonomy


def test_matches_prompt_messy_resume_aliases() -> None:
    text = "Experience with NodeJS, Vue 3, C++, and sklearn in production."
    result = extract_skills(text)
    assert result["canonical_skills"] == ["cpp", "nodejs", "scikit-learn", "vue"]
    assert result["matched_aliases"] == ["NodeJS", "Vue 3", "C++", "sklearn"]


def test_matches_cpp_and_csharp_with_punctuation() -> None:
    result = extract_skills("Systems engineering in C++, C#, and cpp.")
    assert result["canonical_skills"] == ["cpp", "csharp"]
    assert "C++" in result["matched_aliases"]
    assert "C#" in result["matched_aliases"]


def test_matches_dotnet_variants_and_blocks_domain_names() -> None:
    good = extract_skills("Backend APIs built with .NET, ASP.NET Core, and dotnet.")
    assert good["canonical_skills"] == ["dotnet"]

    trap = extract_skills("Check docs at example.net or company.net/careers.")
    assert trap["canonical_skills"] == []


def test_matches_nodejs_and_vuejs_without_partial_js_hit() -> None:
    result = extract_skills("Built apps using Node.js and Vue.js.")
    assert result["canonical_skills"] == ["nodejs", "vue"]
    assert "javascript" not in result["canonical_skills"]


def test_false_positive_trap_go_vs_google_and_good() -> None:
    result = extract_skills("Used Google Sheets, Google Docs, and demonstrated good leadership goals.")
    assert "go" not in result["canonical_skills"]
    assert result["canonical_skills"] == []


def test_false_positive_trap_r_vs_react_and_words() -> None:
    result = extract_skills("Frontend engineer building React, Redux, and RESTful interfaces.")
    assert "r" not in result["canonical_skills"]
    assert result["canonical_skills"] == ["react", "redux", "rest-api"]


def test_false_positive_trap_filenames_with_extensions() -> None:
    result = extract_skills("Edited main.py, server.js, and styles.css yesterday.")
    assert result["canonical_skills"] == []


def test_false_positive_trap_java_inside_javascript() -> None:
    result = extract_skills("Frontend stack: JavaScript, TypeScript, HTML5, CSS3.")
    assert "java" not in result["canonical_skills"]
    assert result["canonical_skills"] == ["css", "html", "javascript", "typescript"]


def test_true_positive_short_skills_with_delimiters() -> None:
    result = extract_skills("Languages: Go, R/Python, TS/JS.")
    assert result["canonical_skills"] == ["go", "javascript", "python", "r", "typescript"]


def test_deduplicates_and_sorts_canonical_skills() -> None:
    result = extract_skills("Python, python, PYTHON, Python3, docker, Docker")
    assert result["canonical_skills"] == ["docker", "python"]
    assert result["matched_aliases"] == ["Python", "python", "PYTHON", "Python3", "docker", "Docker"]


def test_matches_skills_before_trailing_sentence_period() -> None:
    result = extract_skills("I build ML services with Python, FastAPI, and PostgreSQL.")
    assert result["canonical_skills"] == ["fastapi", "postgresql", "python"]


@pytest.mark.parametrize("empty_input", ["", "   ", "\n\t  ", None])
def test_empty_or_whitespace_text_returns_empty_lists(empty_input: str | None) -> None:
    result = extract_skills(empty_input)  # type: ignore[arg-type]
    assert result == {"canonical_skills": [], "matched_aliases": []}


def test_longest_alias_wins_on_overlapping_spans() -> None:
    only_rn = extract_skills("Built cross-platform mobile apps with React Native.")
    assert only_rn["canonical_skills"] == ["react-native"]

    both = extract_skills("Web UI in React and mobile apps in React Native.")
    assert both["canonical_skills"] == ["react", "react-native"]


def test_handles_multiline_and_extra_whitespace_inside_aliases() -> None:
    result = extract_skills("Worked with Node  js and scikit\nlearn pipelines.")
    assert result["canonical_skills"] == ["nodejs", "scikit-learn"]


def test_non_string_input_raises_type_error() -> None:
    with pytest.raises(TypeError):
        extract_skills(12345)  # type: ignore[arg-type]


def test_custom_taxonomy_override_works() -> None:
    custom = {"elixir": ["elixir", "phoenix"]}
    result = extract_skills("Built real-time chat with Phoenix and Elixir.", taxonomy=custom)
    assert result["canonical_skills"] == ["elixir"]
    assert result["matched_aliases"] == ["Phoenix", "Elixir"]
