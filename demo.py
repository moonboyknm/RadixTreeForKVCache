"""Run a readable walkthrough of the educational RadixTreeNode prototype."""

from __future__ import annotations

from radix_tree import RadixTreeNode, create_root, get_key_fn, validate_tree


def print_tree(node: RadixTreeNode, indent: str = "") -> None:
    """Print a tree using only inspectable node state."""
    label = "ROOT" if node.is_root() else f"Node #{node.uuid}"
    print(
        f"{indent}{label}: key={node.key}, value={node.value}, "
        f"timestamp={node.timestamp}, ref_count={node.ref_count}, "
        f"leaf={node.is_leaf()}"
    )
    for child in node.children.values():
        print_tree(child, indent + "  ")


def main() -> None:
    key_fn = get_key_fn(page_size=1)
    root = create_root(key_fn)

    node = RadixTreeNode(key_fn)
    node.set_key_value([10, 20, 30, 40], [0, 1, 2, 3])
    node.ref_count = 1
    node.set_parent(root)

    print("Initial node")
    print(node.to_dict())
    print(f"Parent is root: {node.parent is root}; root children: {list(root.children)}")
    print_tree(root)

    input_ids = [10, 20, 99]
    print(f"\nget_match_len({input_ids}) = {node.get_match_len(input_ids)} (tokens 10, 20 match)")

    print("\nSplit the original node at position 2")
    prefix = node.split_at(2)
    print(f"New prefix is Node #{prefix.uuid}; original suffix remains Node #{node.uuid}.")
    print(f"Original node was a leaf before split; its suffix is still a leaf: {node.is_leaf()}")
    print(f"The prefix is not a leaf because it contains the suffix: {prefix.is_leaf()}")
    print_tree(root)

    print("\nAdd branch [99, 100] below prefix [10, 20]")
    branch = RadixTreeNode(key_fn)
    branch.set_key_value([99, 100], [4, 5])
    print(f"New branch is a leaf before attachment: {branch.is_leaf()}")
    branch.set_parent(prefix)
    print(f"New branch is a leaf after attachment: {branch.is_leaf()}")
    print(f"Prefix remains non-leaf after branching: {prefix.is_leaf()}")
    print_tree(root)

    validate_tree(root)
    print("\nValidation passed: UUIDs, timestamps, values, and parent links are coherent.")


if __name__ == "__main__":
    main()
