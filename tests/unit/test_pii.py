from __future__ import annotations

from advanced_rag.ingestion.pii import mask_pii


def test_mask_pii_masks_half_of_email_and_phone_characters() -> None:
    text = "Email: a@example.com; phone: 1234567890; date: 2024-11-29."

    masked = mask_pii(text)

    assert masked == ("Email: a@*x*m*l*.c*m; phone: 1*3*5*7*9*; date: 2024-11-29.")


def test_mask_pii_leaves_text_without_pii_unchanged() -> None:
    text = "No contact details are present. Years: 2020 2021."

    assert mask_pii(text) == text
