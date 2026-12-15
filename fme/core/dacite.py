"""Facade over the ``dacite`` library; all of ``fme`` loads configs through it.

On top of plain ``dacite.from_dict``, this adds tagged-union dispatch. A union
is *tagged* when it has at least two non-None options and every non-None option
is a dataclass with a field named ``type`` annotated ``Literal[...]``. Plain
dacite tries each union option in turn and discards their errors, so a typo
inside a union-typed field surfaces only as an opaque ``UnionMatchError``.
For a tagged union, :func:`from_dict` instead picks a single option and parses
only that one, so its own error (unexpected key, ``__post_init__`` failure,
...) propagates:

- if the data has a ``type`` key, the option whose ``Literal`` contains that
  value is chosen;
- otherwise the option whose ``type`` field has a default is chosen, which
  must be exactly one option;
- ``None`` passes through for Optional unions.

The chosen option keeps its ``type`` field. Tagged unions are dispatched
wherever they are reachable from the loaded dataclass: in fields at any nesting
depth, inside Optional, and as container item/value types. Unions that are not
tagged keep plain dacite behavior.
"""

import dataclasses
import functools
import types
import typing
from collections.abc import Callable, Hashable, Mapping
from typing import Any, Literal, TypeVar

import dacite
from dacite import (
    Config,
    DaciteError,
    DaciteFieldError,
    MissingValueError,
    UnexpectedDataError,
    UnionMatchError,
    WrongTypeError,
)
from dacite.generics import get_concrete_type_hints

__all__ = [
    "Config",
    "DaciteError",
    "DaciteFieldError",
    "MissingValueError",
    "TaggedUnionError",
    "UnexpectedDataError",
    "UnionMatchError",
    "WrongTypeError",
    "from_dict",
]

T = TypeVar("T")

_TAG = "type"


class TaggedUnionError(DaciteFieldError):
    """Raised when a tagged union option cannot be chosen from the data."""

    def __init__(self, message: str, field_path: str | None = None):
        super().__init__(field_path=field_path)
        self.message = message

    def __str__(self) -> str:
        return f'{self.message} (field "{self.field_path}")'


@dataclasses.dataclass(frozen=True)
class _TaggedOption:
    data_class: type
    tags: tuple[Any, ...]
    has_default: bool


def _is_union(type_: Any) -> bool:
    return typing.get_origin(type_) in (typing.Union, types.UnionType)


def _tagged_option(type_: Any, localns: Any) -> _TaggedOption | None:
    if not (isinstance(type_, type) and dataclasses.is_dataclass(type_)):
        return None
    fields = {f.name: f for f in dataclasses.fields(type_)}
    if _TAG not in fields:
        return None
    try:
        hints = get_concrete_type_hints(type_, localns=localns)
    except NameError:
        return None
    if typing.get_origin(hints[_TAG]) is not Literal:
        return None
    tag_field = fields[_TAG]
    has_default = (
        tag_field.default is not dataclasses.MISSING
        or tag_field.default_factory is not dataclasses.MISSING
    )
    return _TaggedOption(
        data_class=type_,
        tags=typing.get_args(hints[_TAG]),
        has_default=has_default,
    )


def _tagged_options(union: Any, localns: Any) -> tuple[_TaggedOption, ...] | None:
    """Return the options of ``union`` if it is a tagged union, else None."""
    non_none = [arg for arg in typing.get_args(union) if arg is not type(None)]
    if len(non_none) < 2:
        return None
    options = []
    for arg in non_none:
        option = _tagged_option(arg, localns)
        if option is None:
            return None
        options.append(option)
    return tuple(options)


@functools.cache
def _find_tagged_unions(
    data_class: Any, localns: Any
) -> tuple[tuple[Any, tuple[_TaggedOption, ...]], ...]:
    """Find every tagged union reachable from the fields of ``data_class``.

    Walks field types recursively: into nested dataclasses (including every
    union option), union arguments, and generic arguments of containers.
    """
    found: dict[Any, tuple[_TaggedOption, ...]] = {}
    seen: set[Any] = set()

    def visit(type_: Any) -> None:
        try:
            if type_ in seen:
                return
            seen.add(type_)
        except TypeError:  # unhashable annotation, e.g. a Literal of a list
            return
        origin = typing.get_origin(type_)
        if origin is Literal:
            return
        if dataclasses.is_dataclass(type_) or (
            origin is not None and dataclasses.is_dataclass(origin)
        ):
            try:
                hints = get_concrete_type_hints(type_, localns=localns)
            except NameError:
                # dacite raises ForwardReferenceError when it reaches this type
                return
            for hint in hints.values():
                visit(hint)
            return
        if _is_union(type_):
            options = _tagged_options(type_, localns)
            if options is not None:
                found[type_] = options
        for arg in typing.get_args(type_):
            visit(arg)

    visit(data_class)
    return tuple(found.items())


def _format_tags(options: tuple[_TaggedOption, ...]) -> str:
    return ", ".join(repr(tag) for option in options for tag in option.tags)


def _choose_option(options: tuple[_TaggedOption, ...], data: Mapping[str, Any]) -> type:
    if _TAG in data:
        tag = data[_TAG]
        matches = [option for option in options if tag in option.tags]
        if len(matches) == 0:
            raise TaggedUnionError(
                f"unknown {_TAG} {tag!r}, expected one of: {_format_tags(options)}"
            )
        if len(matches) > 1:
            names = ", ".join(option.data_class.__name__ for option in matches)
            raise TaggedUnionError(
                f"{_TAG} {tag!r} is ambiguous, it matches options: {names}"
            )
        return matches[0].data_class
    defaults = [option for option in options if option.has_default]
    if len(defaults) != 1:
        names = ", ".join(option.data_class.__name__ for option in defaults)
        raise TaggedUnionError(
            f'"{_TAG}" is required because {len(defaults)} options have a '
            f"default {_TAG} (exactly one is needed to omit it){': ' if names else ''}"
            f"{names}; expected one of: {_format_tags(options)}"
        )
    return defaults[0].data_class


def _make_hook(
    options: tuple[_TaggedOption, ...], config: Config
) -> Callable[[Any], Any]:
    def hook(data: Any) -> Any:
        # None (Optional) and already-built values go on to plain dacite.
        if not isinstance(data, Mapping):
            return data
        option = _choose_option(options, data)
        return dacite.from_dict(data_class=option, data=data, config=config)

    return hook


def from_dict(data_class: type[T], data: Any, config: Config | None = None) -> T:
    """Create a dataclass instance from a dictionary, as ``dacite.from_dict``.

    Tagged unions reachable from ``data_class`` are dispatched on their
    ``type`` key (see the module docstring). Type hooks passed in ``config``
    take precedence over the dispatch hooks.
    """
    config = config or Config()
    # cast: classes are hashable, but mypy does not treat type[T] as Hashable
    tagged_unions = _find_tagged_unions(
        typing.cast(Hashable, data_class), config.hashable_forward_references
    )
    if len(tagged_unions) == 0:
        return dacite.from_dict(data_class=data_class, data=data, config=config)
    for union, options in tagged_unions:
        for option in options:
            if option.data_class in config.type_hooks:
                # dacite would re-apply the hook to the instance the dispatch
                # hook already built, failing with an opaque UnionMatchError.
                raise ValueError(
                    f"type_hooks entry for {option.data_class.__name__} is not "
                    f"supported because it is an option of tagged union {union}; "
                    "register the hook on the union instead"
                )
    type_hooks: dict[Any, Callable[[Any], Any]] = {}
    dispatch_config = dataclasses.replace(config, type_hooks=type_hooks)
    for union, options in tagged_unions:
        type_hooks[union] = _make_hook(options, dispatch_config)
    type_hooks.update(config.type_hooks)
    return dacite.from_dict(data_class=data_class, data=data, config=dispatch_config)
