"""
YARA rule wrapper for Sentinel Layer 5.

YARA is the modern, flexible pattern engine — rules combine strings, hex,
and boolean conditions. We compile a directory of .yar/.yara files (e.g.
the YARA-Forge Core ruleset) and scan files against the compiled bundle.

Persistence: yara-python's Rules.save() / Rules.load() use a binary cache
that is stable across yara-python minor versions. We accept that and
document the regeneration command in the README.

Safety: this module handles YARA rule text and file bytes only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yara


@dataclass
class YaraMatch:
    """One match emitted by YaraRules.scan_file."""
    rule: str
    tags: List[str]
    namespace: str
    meta: Dict[str, Any] = field(default_factory=dict)


class YaraRules:
    """Compiled YARA rules bundle with file/dir loaders + binary persistence."""

    def __init__(self, compiled: yara.Rules, rule_count: int = 0, skipped_files: int = 0) -> None:
        self.compiled = compiled
        self.rule_count = rule_count
        self.skipped_files = skipped_files

    @classmethod
    def compile_from_file(cls, yar_path: Path) -> "YaraRules":
        compiled = yara.compile(filepath=str(yar_path))
        count = _count_rules(compiled)
        return cls(compiled=compiled, rule_count=count)

    @classmethod
    def compile_from_dir(cls, rules_dir: Path) -> "YaraRules":
        """
        Compile every .yar/.yara file under `rules_dir`. Files that fail
        to compile are skipped and counted (no per-file error escalates).
        """
        rules_dir = Path(rules_dir)
        files = sorted(
            [p for p in rules_dir.rglob("*") if p.suffix.lower() in (".yar", ".yara")]
        )
        good = {}
        skipped = 0
        for p in files:
            try:
                yara.compile(filepath=str(p))
            except yara.SyntaxError:
                skipped += 1
                continue
            except Exception:
                skipped += 1
                continue
            good[p.stem] = str(p)
        if not good:
            compiled = yara.compile(source="rule _empty { condition: false }")
            return cls(compiled=compiled, rule_count=0, skipped_files=skipped)
        compiled = yara.compile(filepaths=good)
        count = _count_rules(compiled)
        return cls(compiled=compiled, rule_count=count, skipped_files=skipped)

    def scan_file(self, file_path: str, timeout: int = 30) -> List[YaraMatch]:
        try:
            yara_matches = self.compiled.match(file_path, timeout=timeout)
        except yara.TimeoutError:
            return []
        except yara.Error:
            return []
        return [_to_match(m) for m in yara_matches]

    def scan_bytes(self, data: bytes, timeout: int = 30) -> List[YaraMatch]:
        try:
            yara_matches = self.compiled.match(data=data, timeout=timeout)
        except yara.TimeoutError:
            return []
        except yara.Error:
            return []
        return [_to_match(m) for m in yara_matches]

    def save(self, out_path: Path) -> None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self.compiled.save(str(out_path))

    @classmethod
    def load(cls, in_path: Path) -> "YaraRules":
        compiled = yara.load(str(in_path))
        return cls(compiled=compiled, rule_count=_count_rules(compiled))


def _to_match(m: "yara.Match") -> YaraMatch:
    """Adapt a yara-python Match into our YaraMatch dataclass.

    `m.meta` is a dict on modern yara-python builds; defensively coerce to
    a plain dict so consumers never see a weird native type.
    """
    raw_meta = getattr(m, "meta", None) or {}
    try:
        meta = {str(k): v for k, v in dict(raw_meta).items()}
    except Exception:
        meta = {}
    return YaraMatch(
        rule=m.rule,
        tags=list(m.tags),
        namespace=m.namespace,
        meta=meta,
    )


def _count_rules(compiled: yara.Rules) -> int:
    """Best-effort rule count. yara-python may not expose len() on Rules."""
    try:
        return sum(1 for _ in compiled)
    except TypeError:
        # Some yara-python versions don't make Rules iterable; fall back.
        return 0
