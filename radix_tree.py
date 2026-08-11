"""A small, pure-Python reference implementation of a radix-tree node.

This module intentionally models only the logical node mechanics used by
mini-SGLang's ``RadixTreeNode``.  Its ``value`` entries are dummy cache-slot
indices; no cache, tensors, or eviction policy are implemented here.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import TypeAlias


Key: TypeAlias = list[int]
Value: TypeAlias = list[int]
ChildKey: TypeAlias = int | tuple[int, ...]
KeyFunction: TypeAlias = Callable[[Key], ChildKey]


def get_key_fn(page_size: int) -> KeyFunction:
    """Return the child-dictionary key function used by a radix tree.

    A page size of one indexes a child by its first token.  Larger page sizes
    index it by a tuple containing its first page of tokens.
    """
    if page_size < 1:
        raise ValueError("page_size must be at least 1")
    if page_size == 1:
        return lambda key: key[0]
    return lambda key: tuple(key[:page_size])


class RadixTreeNode:
    """One compressed, contiguous chunk in a radix tree."""

    counter: int = 0

    def __init__(self, key_fn: KeyFunction, tic: int | None = None) -> None:
        self.key_fn = key_fn
        self.children: dict[ChildKey, RadixTreeNode] = {}
        self._parent: RadixTreeNode | None = None
        self.ref_count: int = 0
        self.uuid: int = RadixTreeNode.counter
        RadixTreeNode.counter += 1
        self.timestamp: int = tic if tic is not None else time.monotonic_ns()

        # A root is normally initialized to empty lists. Other nodes receive
        # their aligned token/slot chunks through set_key_value().
        self._key: Key = []
        self._value: Value = []
        self._length: int = 0

    def set_key_value(self, key: Key, value: Value) -> None:
        """Set this node's aligned token IDs and dummy KV-cache slot indices."""
        assert len(key) == len(value)
        self._key = key
        self._value = value
        self._length = len(key)

    def set_parent(self, parent: RadixTreeNode) -> None:
        """Attach this node to *parent*, indexed by this chunk's first page."""
        self._parent = parent
        parent.children[self.key_fn(self._key)] = self

    @property
    def key(self) -> Key:
        """The contiguous token-ID chunk stored by this node."""
        return self._key

    @property
    def length(self) -> int:
        return self._length

    @property
    def parent(self) -> RadixTreeNode:
        assert self._parent is not None
        return self._parent

    @property
    def value(self) -> Value:
        return self._value

    def is_root(self) -> bool:
        return self._parent is None

    def is_leaf(self) -> bool:
        return len(self.children) == 0

    def get_match_len(self, input_ids: list[int]) -> int:
        """Return the number of leading token IDs shared with ``input_ids``."""
        match_length = 0
        for node_token, input_token in zip(self._key, input_ids):
            if node_token != input_token:
                break
            match_length += 1
        return match_length

    def split_at(self, pos: int) -> RadixTreeNode:
        """Split this chunk at ``pos`` and return the new prefix node.

        The original object becomes the suffix, while one new node becomes its
        prefix and takes its original position in the tree.
        """
        assert 0 < pos < self.length
        parent = self.parent

        new_node = RadixTreeNode(self.key_fn, self.timestamp)
        new_node.set_key_value(self._key[:pos], self._value[:pos])
        new_node.set_parent(parent)
        new_node.ref_count = self.ref_count

        self.set_key_value(self._key[pos:], self._value[pos:])
        self.set_parent(new_node)

        return new_node

    def to_dict(self) -> dict[str, object]:
        """Return a non-recursive, JSON-serializable snapshot of this node."""
        return {
            "uuid": self.uuid,
            "key": list(self._key),
            "value": list(self._value),
            "length": self._length,
            "ref_count": self.ref_count,
            "timestamp": self.timestamp,
            "parent_uuid": None if self._parent is None else self._parent.uuid,
            "child_uuids": [child.uuid for child in self.children.values()],
            "is_root": self.is_root(),
            "is_leaf": self.is_leaf(),
        }

    def __lt__(self, other: RadixTreeNode) -> bool:
        return self.timestamp < other.timestamp


def create_root(key_fn: KeyFunction) -> RadixTreeNode:
    """Create the empty sentinel node that anchors a radix tree."""
    return RadixTreeNode(key_fn)


def validate_tree(root: RadixTreeNode) -> None:
    """Raise ``AssertionError`` if basic tree links or node state are invalid."""
    assert root.is_root(), "validation must start at the root"
    assert root._parent is None, "root must not have a parent"

    visited: set[int] = set()

    def visit(node: RadixTreeNode) -> None:
        node_identity = id(node)
        assert node_identity not in visited, "cycle or shared child detected"
        visited.add(node_identity)

        assert len(node._key) == len(node._value), "key/value lengths differ"
        assert node._length == len(node._key), "stored length is incorrect"

        for child_key, child in node.children.items():
            assert child._parent is node, "child parent link is broken"
            assert child_key == node.key_fn(child._key), "child dictionary key is incorrect"
            assert not child.is_root(), "child must have a parent"
            visit(child)

    visit(root)
