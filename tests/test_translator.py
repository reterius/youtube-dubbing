"""translator budget polish — never hard-cut meaning."""

from src.translator import _soft_budget_polish, _trim_to_budget


def test_soft_polish_drops_filler_keeps_full_question():
    text = (
        "Because if you don't really have a connection, "
        "how are you going to bring the action forth?"
    )
    out = _soft_budget_polish(text)
    assert "really" not in out.lower()
    assert "how are you going to bring the action forth?" in out.lower()
    assert out.endswith("?")


def test_soft_polish_never_chops_to_how_are_you():
    text = (
        "Because if you don't have a connection, "
        "how are you going to bring the action forth?"
    )
    # Old hard-trim with budget=10 produced: "... how are you."
    out = _trim_to_budget(text, budget=10)
    assert "how are you going" in out.lower()
    assert not out.rstrip(".!?").lower().endswith("how are you")


def test_soft_polish_empty_safe():
    assert _soft_budget_polish("") == ""
