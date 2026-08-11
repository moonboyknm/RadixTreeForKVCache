# Educational RadixTreeNode Prototype

This is a small, standalone, pure-Python reference implementation of the
logical `RadixTreeNode` mechanics from mini-SGLang. It is designed to be read,
tested, inspected, and later used by a visualizer. It is **not** a KV-cache
manager and does not implement tensors, GPU memory, eviction, inference, or
scheduling.

`key` is a list of token IDs and `value` is the aligned list of dummy KV-cache
indices. A node holds one compressed contiguous token chunk; a parent/child
path represents a longer token sequence.

```text
ROOT
└── [10, 20] -> [0, 1]
    ├── [30, 40] -> [2, 3]
    └── [99, 100] -> [4, 5]
```

Calling `split_at(2)` on `[10, 20, 30, 40]` creates a new prefix node
`[10, 20]` and leaves the original object as suffix `[30, 40]`. The new prefix
preserves the original timestamp and `ref_count`.

Timestamps are monotonic ordering metadata. `ref_count` is logical node
protection metadata. UUID is debugging/visualization identity, not a matching
key. `is_leaf()` is true exactly when a node has no children.

## Run

From this directory:

```bash
python demo.py
python -m unittest -v test_radix_tree.py
```

`to_dict()` returns a non-recursive, JSON-serializable node snapshot, and
`validate_tree(root)` checks basic structural invariants after mutations.

## Interactive visualizer

Open [web/index.html](web/index.html) directly in a modern browser. It is a
dependency-free static SVG visualizer with an eight-step replay of prefix
matching, `split_at(2)`, and branch creation. Its small JavaScript model
reproduces the observable `RadixTreeNode` transitions for the browser; it does
not alter or communicate with the Python prototype.
