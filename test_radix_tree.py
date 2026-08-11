"""Tests for the educational pure-Python RadixTreeNode prototype."""

import unittest

from radix_tree import RadixTreeNode, create_root, get_key_fn, validate_tree


class RadixTreeNodeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.key_fn = get_key_fn(1)

    def make_node(self, key: list[int], value: list[int], *, timestamp: int = 123) -> RadixTreeNode:
        node = RadixTreeNode(self.key_fn, timestamp)
        node.set_key_value(key, value)
        return node

    def test_basic_construction(self) -> None:
        start = RadixTreeNode.counter
        node = RadixTreeNode(self.key_fn, 123)
        self.assertEqual(node.uuid, start)
        self.assertEqual(node.timestamp, 123)
        self.assertEqual(node.ref_count, 0)
        self.assertIsNone(node._parent)
        self.assertEqual(node.children, {})

    def test_set_key_value(self) -> None:
        node = RadixTreeNode(self.key_fn)
        node.set_key_value([10, 20], [4, 5])
        self.assertEqual(node.key, [10, 20])
        self.assertEqual(node.value, [4, 5])
        self.assertEqual(node.length, 2)
        with self.assertRaises(AssertionError):
            node.set_key_value([1], [1, 2])

    def test_root_behavior(self) -> None:
        root = create_root(self.key_fn)
        self.assertTrue(root.is_root())
        self.assertIsNone(root._parent)

    def test_parent_child_relationship_and_leaf_behavior(self) -> None:
        root = create_root(self.key_fn)
        child = self.make_node([10], [0])
        self.assertTrue(child.is_leaf())
        child.set_parent(root)
        self.assertIs(child.parent, root)
        self.assertIs(root.children[10], child)
        self.assertFalse(child.is_root())
        self.assertFalse(root.is_leaf())

    def test_get_match_len(self) -> None:
        node = self.make_node([10, 20, 30], [0, 1, 2])
        self.assertEqual(node.get_match_len([99, 20]), 0)
        self.assertEqual(node.get_match_len([10, 20, 30]), 3)
        self.assertEqual(node.get_match_len([10, 20, 99]), 2)
        self.assertEqual(node.get_match_len([10, 20]), 2)
        self.assertEqual(node.get_match_len([10, 20, 30, 40]), 3)

    def test_split_at_preserves_structure_and_metadata(self) -> None:
        root = create_root(self.key_fn)
        node = self.make_node([10, 20, 30, 40], [0, 1, 2, 3], timestamp=777)
        node.ref_count = 5
        original_uuid = node.uuid
        node.set_parent(root)

        prefix = node.split_at(2)

        self.assertNotEqual(prefix.uuid, original_uuid)
        self.assertEqual(node.uuid, original_uuid)
        self.assertEqual(prefix.key, [10, 20])
        self.assertEqual(prefix.value, [0, 1])
        self.assertEqual(node.key, [30, 40])
        self.assertEqual(node.value, [2, 3])
        self.assertEqual(prefix.timestamp, 777)
        self.assertEqual(prefix.ref_count, 5)
        self.assertIs(prefix.parent, root)
        self.assertIs(node.parent, prefix)
        self.assertIs(root.children[10], prefix)
        self.assertIs(prefix.children[30], node)
        validate_tree(root)

    def test_split_at_with_branching(self) -> None:
        root = create_root(self.key_fn)
        node = self.make_node([10, 20, 30, 40], [0, 1, 2, 3])
        node.set_parent(root)
        prefix = node.split_at(2)
        branch = self.make_node([99, 100], [4, 5])
        branch.set_parent(prefix)

        self.assertIs(prefix.children[30], node)
        self.assertIs(prefix.children[99], branch)
        self.assertIs(node.parent, prefix)
        self.assertIs(branch.parent, prefix)
        self.assertFalse(prefix.is_leaf())
        validate_tree(root)

    def test_timestamp_ordering(self) -> None:
        later = RadixTreeNode(self.key_fn, 100)
        earlier = RadixTreeNode(self.key_fn, 50)
        latest = RadixTreeNode(self.key_fn, 200)
        self.assertTrue(earlier < later < latest)

    def test_page_key_function_and_inspection(self) -> None:
        self.assertEqual(get_key_fn(2)([10, 20, 30]), (10, 20))
        node = self.make_node([10], [0])
        snapshot = node.to_dict()
        self.assertEqual(snapshot["key"], [10])
        self.assertIsNone(snapshot["parent_uuid"])
        self.assertEqual(snapshot["child_uuids"], [])


if __name__ == "__main__":
    unittest.main()
