"""Test Touchstone comment filtering with more than one ignored substring."""
from io import StringIO

import pytest

from skrf.io.touchstone import Touchstone


@pytest.mark.parametrize(
    ("ignored", "remaining"),
    [
        (None, ["alpha hidden", "beta visible", "omega hidden"]),
        ([], ["Created with skrf", "alpha hidden", "beta visible", "omega hidden"]),
        (["alpha"], ["Created with skrf", "beta visible", "omega hidden"]),
        (["alpha", "omega"], ["Created with skrf", "beta visible"]),
        (["omega", "alpha"], ["Created with skrf", "beta visible"]),
        (["alpha", "alpha"], ["Created with skrf", "beta visible", "omega hidden"]),
        (["absent", "omega"], ["Created with skrf", "alpha hidden", "beta visible"]),
        (["hidden", "beta"], ["Created with skrf"]),
        (["", "omega"], []),
    ],
)
def test_multiple_ignored_comments(ignored, remaining):
    source = StringIO(
        "! Created with skrf\n! alpha hidden\n! beta visible\n! omega hidden\n"
        "# GHz S RI R 50\n1 0.2 0.3\n"
    )
    source.name = "test.s1p"
    touchstone = Touchstone(source)
    original = touchstone.comments
    expected = "".join(f" {line}\n" for line in remaining)
    assert touchstone.get_comments(ignored) == expected
    assert touchstone.comments == original
    # A filtered read must not permanently remove the original comments.
    assert touchstone.get_comments([]) == original + "\n"
