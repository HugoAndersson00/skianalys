"""Who skied, where and when: per-clip run details, with guesses from the filename."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, fields
from pathlib import Path

DISCIPLINES = ("SL", "GS", "SG", "DH")


@dataclass
class RunInfo:
    athlete: str = ""
    date: str = ""  # ISO, e.g. "2026-09-08"
    discipline: str = ""  # one of DISCIPLINES, or empty
    place: str = ""
    run: str = ""  # e.g. "åk 3" or "(4)"

    @property
    def session_key(self) -> tuple[str, str, str]:
        """Runs from the same session share date, discipline and place."""
        return (self.date, self.discipline, self.place.casefold())

    def display_name(self, fallback: str = "") -> str:
        name = " ".join(part for part in (self.athlete, self.run) if part)
        return name or fallback

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> RunInfo:
        known = {f.name for f in fields(cls)}
        return cls(**{k: str(v) for k, v in data.items() if k in known})


_DATE = re.compile(r"(?<!\d)(\d{2})(\d{2})(\d{2})(?!\d)")  # YYMMDD
# Directly before a YYMMDD date ('HugoAGS241205'), else as a word of its own.
_DISCIPLINE_BEFORE_DATE = re.compile(r"(SL|GS|SG|DH)(?=\d{6}(?!\d))")
_DISCIPLINE = re.compile(r"(?<![A-Za-z])(SL|GS|SG|DH)(?![A-Za-z])")
_RUN = re.compile(r"\b(åk\s*\d+)\b|(\(\d+\)(?:\s*\(\d+\))*)\s*$", re.IGNORECASE)
# Names cameras and phones give their files ('IMG_1234', 'Video', 'VID_20261027_142054'):
# they name no athlete, and taking them for one would block matching the skier's watch.
_CAMERA_NAME = re.compile(
    r"(?:img|vid|mvi|mov|dsc[fn]?|dji|gopr|gp|gx|gh|pxl|mah|clip|video|movie|film|"
    r"trim|recording|screen ?recording|untitled)[\s_\-.]*[\d_\-.\s()]*",
    re.IGNORECASE,
)


def _words(text: str) -> str:
    """'HjalmarFolkesson' -> 'Hjalmar Folkesson', 'HugoA' -> 'Hugo A'; tidy spacing."""
    text = re.sub(r"(?<=[a-zåäö])(?=[A-ZÅÄÖ])", " ", text)
    return " ".join(text.replace(",", " ").split())


def guess_run_info(video: str | Path) -> RunInfo:
    """Best guess from names like 'Oslo 260908 SL Hugo A (4)', 'ErikSL241119 (2)',
    'Elin GS Björnrike 260324 (3)' or 'Björnrike 260210 Hugo A åk 3'.

    Rule of thumb from these names: when the date comes before the athlete's name the
    text before the date is the place; when the discipline comes first, the name is
    before it and the place after.
    """
    stem = Path(video).stem
    info = RunInfo()
    if _CAMERA_NAME.fullmatch(stem.strip()):
        return info

    run = _RUN.search(stem)
    if run:
        info.run = (run.group(1) or run.group(2)).strip()
        stem = (stem[: run.start()] + stem[run.end() :]).strip()

    date = _DATE.search(stem)
    discipline = _DISCIPLINE_BEFORE_DATE.search(stem) or _DISCIPLINE.search(stem)
    if date:
        yy, mm, dd = date.groups()
        if 1 <= int(mm) <= 12 and 1 <= int(dd) <= 31:
            info.date = f"20{yy}-{mm}-{dd}"
        else:
            date = None
    if discipline:
        info.discipline = discipline.group(1)

    # Cut the name into text pieces around the date and discipline tokens.
    cuts = sorted((m.start(), m.end()) for m in (date, discipline) if m)
    pieces, last = [], 0
    for start, end in cuts:
        pieces.append(stem[last:start])
        last = end
    pieces.append(stem[last:])
    pieces = [_words(p) for p in pieces]
    texts = [p for p in pieces if p]

    if not texts:
        return info
    if len(texts) == 1:
        info.athlete = texts[0]
    elif date and (not discipline or date.start() < discipline.start()):
        info.place, info.athlete = texts[0], " ".join(texts[1:])  # 'Oslo 260908 SL Hugo A'
    else:
        info.athlete, info.place = texts[0], " ".join(texts[1:])  # 'Elin GS Björnrike 260324'
    return info
