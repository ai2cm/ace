import pytest

from fme.core.vertical_names import ParsedVerticalName, parse_vertical_varname


@pytest.mark.parametrize(
    "name, expected",
    [
        ("specific_humidity_3", ParsedVerticalName("specific_humidity", 3)),
        ("temp_10", ParsedVerticalName("temp", 10)),
        ("temp_10_suffix", None),
        ("surface_var", None),
    ],
)
def test_parse_vertical_varname(name, expected):
    assert parse_vertical_varname(name) == expected
