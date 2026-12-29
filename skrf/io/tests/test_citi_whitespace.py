"""Whitespace around CITI header fields should not change the numeric data."""
import numpy as np
import pytest

from skrf.io.citi import Citi


@pytest.mark.parametrize(
    ("separator", "indent", "lowercase"),
    [
        (" ", "", False),
        ("  ", "", False),
        ("\t", "", False),
        (" \t  ", "", False),
        (" ", "    ", False),
        ("\t", "\t", False),
        ("  ", "  ", True),
    ],
)
def test_citi_header_whitespace(tmp_path, separator, indent, lowercase):
    def header(*tokens):
        keyword, *values = tokens
        if lowercase:
            keyword = keyword.lower()
        return indent + separator.join([keyword, *values])

    path = tmp_path / "whitespace.cti"
    lines = [
        "CITIFILE A.01.01",
        "NAME TEST",
        header("VAR", "bias", "MAG", "2"),
        header("VAR", "FREQ", "MAG", "2"),
        header("DATA", "S[1,1]", "RI"),
        header("DATA", "PortZ[1]", "RI"),
        header("VAR_LIST_BEGIN"),
        "1",
        "2",
        "VAR_LIST_END",
        header("VAR_LIST_BEGIN"),
        "1e9",
        "2e9",
        "VAR_LIST_END",
        header("BEGIN"),
        "0.1,0.2",
        "0.3,0.4",
        "0.4,0.3",
        "0.2,0.1",
        "END",
        header("BEGIN"),
        "50,0",
        "60,0",
        "70,0",
        "80,0",
        "END",
    ]
    path.write_text("\n".join(lines) + "\n")
    citi = Citi(path)
    networks = citi.networks

    assert citi.params == ["bias"]
    assert len(networks) == 2
    for index, expected in enumerate(([0.1 + 0.2j, 0.3 + 0.4j], [0.4 + 0.3j, 0.2 + 0.1j])):
        assert networks[index].params == {"bias": index + 1}
        np.testing.assert_array_equal(networks[index].f, [1e9, 2e9])
        np.testing.assert_allclose(networks[index].s[:, 0, 0], expected)
        np.testing.assert_array_equal(networks[index].z0[:, 0], [50 + 20 * index, 60 + 20 * index])
