"""Mask email addresses and phone numbers in source text."""

from __future__ import annotations

import re
from collections.abc import Callable

_EMAIL_PATTERN = re.compile(
    r"(?<![\w.+-])[A-Z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Z0-9.-]+\.[A-Z]{2,}(?![\w.-])",
    re.IGNORECASE,
)
_PHONE_PATTERN = re.compile(r"(?<!\w)\+?\d(?:[\s().-]*\d){6,14}(?!\w)")
_DATE_PATTERN = re.compile(
    r"(?:\d{4}[-/. ]\d{1,2}[-/. ]\d{1,2}|\d{1,2}[-/. ]\d{1,2}[-/. ]\d{2,4}|"
    r"\d{4}[-/. ]\d{4})"
)


def mask_pii(text: str) -> str:
    """Mask every second letter/digit in detected emails and phone numbers."""
    masked_text = _EMAIL_PATTERN.sub(
        lambda match: _mask_every_other(match.group(), str.isalnum),
        text,
    )
    return _PHONE_PATTERN.sub(_mask_phone, masked_text)


def _mask_phone(match: re.Match[str]) -> str:
    phone_number = match.group()
    if _DATE_PATTERN.fullmatch(phone_number):
        return phone_number
    return _mask_every_other(phone_number, str.isdigit)


def _mask_every_other(value: str, should_mask: Callable[[str], bool]) -> str:
    masked: list[str] = []
    character_index = 0
    for character in value:
        if should_mask(character):
            masked.append("*" if character_index % 2 else character)
            character_index += 1
        else:
            masked.append(character)
    return "".join(masked)
