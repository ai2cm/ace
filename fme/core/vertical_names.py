import dataclasses
import re

_LEVEL_PATTERN = re.compile(r"_(\d+)$")


@dataclasses.dataclass
class ParsedVerticalName:
    name: str
    level: int


def parse_vertical_varname(name: str) -> ParsedVerticalName | None:
    """Split a vertical variable name into base name and level.

    Args:
        name: Variable name, e.g. "specific_humidity_3".

    Returns:
        The parsed name and level, or None if the name does not end in
        "_{number}".
    """
    match = _LEVEL_PATTERN.search(name)
    if match is None:
        return None
    name_without_level = name[: match.start()]
    level = int(match.group(1))
    return ParsedVerticalName(name=name_without_level, level=level)
