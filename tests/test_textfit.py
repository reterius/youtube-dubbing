"""textfit unit tests."""

from src.textfit import (
    is_incomplete_english,
    next_fit_english,
    rewrite_target_words,
    shorten_english,
    window_word_budget,
)


def test_removes_filler_first():
    s = shorten_english("This is really very important news.")
    assert s is not None
    assert "really" not in s.lower()
    assert "very" not in s.lower()
    assert "important" in s.lower() or "news" in s.lower()


def test_drops_words_not_letters():
    s = shorten_english("The moon formed quickly.")
    assert s is not None
    assert "quickl" not in s
    assert len(s.split()) < 4


def test_stops_at_min_words():
    text = "Hello world"
    assert shorten_english(text, min_words=2) is None


def test_incomplete_detects_truncated_question():
    broken = "Because if you don't have a connection, how are you."
    original = (
        "Because if you don't have a connection, "
        "how are you going to bring the action forth?"
    )
    assert is_incomplete_english(broken, original=original) is True


def test_incomplete_allows_complete_short_question():
    assert is_incomplete_english("How can you act?", original=None) is False


def test_incomplete_when_how_question_dropped():
    original = (
        "Because if you don't have a connection, "
        "how are you going to bring the action forth?"
    )
    shortened = "Because if you don't have a connection?"
    assert is_incomplete_english(shortened, original=original) is True


def test_next_fit_safe_shorten_still_works():
    # Filler-only shorten should remain 'shorten' (no LLM needed)
    text = "This is really very important news today."
    nxt, method = next_fit_english(text, min_words=2)
    assert nxt is not None
    assert method == "shorten"
    assert "really" not in nxt.lower()


def test_window_budget_prefers_json_field():
    assert window_word_budget(10.0, max_word_budget=7) == 7
    assert window_word_budget(10.0, max_word_budget=None) == 24  # 10 * 2.4


def test_rewrite_target_jumps_to_window_budget():
    # Over budget → jump to window budget (not peel one)
    assert rewrite_target_words(14, max_words=7) == 7
    # Already within budget → peel one for next audio retry
    assert rewrite_target_words(7, max_words=7) == 6
    # No window budget → peel one
    assert rewrite_target_words(10, max_words=None) == 9


def test_next_fit_passes_window_budget_to_rewrite(monkeypatch):
    seen: dict[str, int] = {}

    def fake_rewrite(text, max_words, source_tr=None):
        seen["max_words"] = max_words
        return "Without a connection, how will you act?"

    monkeypatch.setattr(
        "src.textfit.rewrite_english_for_budget", fake_rewrite
    )
    # No safe shorten path for this tight question → rewrite with window budget
    text = (
        "Because if you don't have a connection, "
        "how are you going to bring the action forth?"
    )
    nxt, method = next_fit_english(text, min_words=2, max_words=8)
    assert method == "rewrite"
    assert nxt is not None
    assert seen["max_words"] == 8
