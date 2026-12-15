import dataclasses
from collections.abc import Mapping
from typing import Literal

import pytest

from fme.core import dacite


@dataclasses.dataclass
class _Inner:
    value: int = 0


@dataclasses.dataclass
class _ChildA:
    type: Literal["a"] = "a"
    size: int = 1


@dataclasses.dataclass
class _ChildB:
    type: Literal["b", "bee"]
    inner: _Inner = dataclasses.field(default_factory=_Inner)

    def __post_init__(self):
        if self.inner.value < 0:
            raise ValueError("inner value must be non-negative")


@dataclasses.dataclass
class _NoDefaultA:
    type: Literal["a"]


@dataclasses.dataclass
class _NoDefaultB:
    type: Literal["b"]


@dataclasses.dataclass
class _Parent:
    child: _ChildA | _ChildB = dataclasses.field(default_factory=_ChildA)
    optional_child: _ChildA | _ChildB | None = None
    children: list[_ChildA | _ChildB] = dataclasses.field(default_factory=list)
    child_map: Mapping[str, _ChildA | _ChildB] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class _Wrapper:
    type: Literal["wrapper"] = "wrapper"
    parent: _Parent = dataclasses.field(default_factory=_Parent)


@dataclasses.dataclass
class _Outer:
    """Tagged union whose option itself holds a tagged union."""

    node: _Wrapper | _ChildB


@dataclasses.dataclass
class _NoDefaultParent:
    child: _NoDefaultA | _NoDefaultB


@dataclasses.dataclass
class _Untagged:
    size: int


@dataclasses.dataclass
class _UntaggedOther:
    name: str


@dataclasses.dataclass
class _UntaggedParent:
    child: _Untagged | _UntaggedOther


def _load(data_class, data):
    return dacite.from_dict(data_class, data, config=dacite.Config(strict=True))


def test_explicit_type_chooses_option():
    parent = _load(_Parent, {"child": {"type": "bee", "inner": {"value": 2}}})
    assert parent.child == _ChildB(type="bee", inner=_Inner(value=2))


def test_default_type_chosen_when_type_absent():
    parent = _load(_Parent, {"child": {"size": 3}})
    assert parent.child == _ChildA(type="a", size=3)


def test_typo_in_option_names_the_bad_key():
    with pytest.raises(dacite.UnexpectedDataError, match="sise"):
        _load(_Parent, {"child": {"type": "a", "sise": 3}})


def test_typo_in_default_option_names_the_bad_key():
    with pytest.raises(dacite.UnexpectedDataError, match="sise"):
        _load(_Parent, {"child": {"sise": 3}})


def test_unknown_type_lists_valid_types():
    with pytest.raises(dacite.TaggedUnionError, match="'c'") as err:
        _load(_Parent, {"child": {"type": "c"}})
    message = str(err.value)
    assert "'a', 'b', 'bee'" in message
    assert '"child"' in message


def test_missing_type_without_unique_default_raises():
    with pytest.raises(dacite.TaggedUnionError, match='"type" is required'):
        _load(_NoDefaultParent, {"child": {}})
    parent = _load(_NoDefaultParent, {"child": {"type": "b"}})
    assert parent.child == _NoDefaultB(type="b")


def test_optional_union_accepts_none_and_dispatches():
    assert _load(_Parent, {"optional_child": None}).optional_child is None
    parent = _load(_Parent, {"optional_child": {"type": "b"}})
    assert parent.optional_child == _ChildB(type="b")
    with pytest.raises(dacite.UnexpectedDataError, match="sise"):
        _load(_Parent, {"optional_child": {"sise": 1}})


def test_containers_of_tagged_unions_dispatch():
    parent = _load(
        _Parent,
        {
            "children": [{"size": 2}, {"type": "b"}],
            "child_map": {"x": {"type": "b"}},
        },
    )
    assert parent.children == [_ChildA(size=2), _ChildB(type="b")]
    assert parent.child_map == {"x": _ChildB(type="b")}
    with pytest.raises(dacite.UnexpectedDataError, match="sise"):
        _load(_Parent, {"children": [{"sise": 2}]})


def test_nested_tagged_union_inside_chosen_option():
    outer = _load(_Outer, {"node": {"parent": {"child": {"type": "b"}}}})
    assert outer.node == _Wrapper(parent=_Parent(child=_ChildB(type="b")))
    with pytest.raises(dacite.UnexpectedDataError, match="sise"):
        _load(_Outer, {"node": {"parent": {"child": {"sise": 1}}}})


def test_post_init_error_in_chosen_option_surfaces():
    with pytest.raises(ValueError, match="must be non-negative"):
        _load(_Parent, {"child": {"type": "b", "inner": {"value": -1}}})


def test_untagged_union_keeps_dacite_behavior():
    parent = _load(_UntaggedParent, {"child": {"name": "x"}})
    assert parent.child == _UntaggedOther(name="x")
    with pytest.raises(dacite.UnionMatchError):
        _load(_UntaggedParent, {"child": {"sise": 1}})


def test_caller_type_hooks_take_precedence():
    hooked = _ChildA(size=99)
    config = dacite.Config(
        strict=True, type_hooks={_ChildA | _ChildB: lambda _: hooked}
    )
    parent = dacite.from_dict(_Parent, {"child": {"type": "b"}}, config=config)
    assert parent.child is hooked


def test_caller_type_hook_on_tagged_option_raises():
    config = dacite.Config(strict=True, type_hooks={_ChildB: lambda data: data})
    with pytest.raises(ValueError, match="register the hook on the union"):
        dacite.from_dict(_Parent, {"child": {"type": "b"}}, config=config)


@dataclasses.dataclass
class _SharedTagA:
    type: Literal["shared"]


@dataclasses.dataclass
class _SharedTagB:
    type: Literal["shared", "b"]


@dataclasses.dataclass
class _SharedTagParent:
    child: _SharedTagA | _SharedTagB


def test_tag_matching_two_options_raises():
    with pytest.raises(dacite.TaggedUnionError, match="ambiguous"):
        _load(_SharedTagParent, {"child": {"type": "shared"}})
    parent = _load(_SharedTagParent, {"child": {"type": "b"}})
    assert parent.child == _SharedTagB(type="b")
