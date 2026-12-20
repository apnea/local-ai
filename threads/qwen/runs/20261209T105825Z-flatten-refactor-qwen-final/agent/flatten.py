"""Flatten a nested mapping into a single-level dict of joined key paths.

Behavior:
- ``dict``, ``list`` and ``tuple`` values are traversed; every other value
  is a leaf and is stored unchanged (type preserved).
- Path segments (dict keys, list/tuple indices) are joined with ``sep``;
  non-string keys are converted with ``str()`` before joining.
- Empty containers produce no entries and are omitted from the result,
  wherever they appear.
- A non-empty ``prefix`` is prepended to every path, joined with ``sep``.
- The input is never mutated. Cyclic references raise ``ValueError``;
  the same sub-object appearing more than once in sibling positions is
  not a cycle and is fully supported.
"""

_CONTAINER_TYPES = (dict, list, tuple)


def flatten(mapping, prefix="", sep=".") -> dict:
    """Return ``mapping`` flattened to ``{joined.path: leaf_value, ...}``.

    Args:
        mapping: The dict to flatten. Nested dicts, lists and tuples are
            walked; each leaf becomes a top-level entry keyed by the
            ``sep``-joined path from the root.
        prefix: Optional path prefix prepended (with ``sep``) to every key.
        sep: Separator joined between path segments; may be any string,
            including multi-character ones.

    Raises:
        TypeError: If ``mapping`` is not a ``dict``.
        ValueError: If the structure contains a cyclic reference.
    """
    if not isinstance(mapping, dict):
        raise TypeError(f"mapping must be a dict, got {type(mapping).__name__}")

    out = {}

    # Containers on the currently walked path, used for cycle detection.
    # The ids give O(1) membership checks; the objects themselves are held
    # so an ancestor cannot be garbage-collected and have its id reused
    # mid-walk. Because the stack is popped when a subtree is finished, a
    # shared sub-object visited twice from sibling branches is not flagged.
    path_objects = []
    path_ids = set()

    def join(path, key):
        if not isinstance(key, str):
            key = str(key)
        return f"{path}{sep}{key}" if path else key

    def walk(container, path):
        path_objects.append(container)
        path_ids.add(id(container))
        if isinstance(container, dict):
            entries = container.items()
        else:  # list or tuple
            entries = enumerate(container)
        for key, value in entries:
            child_path = join(path, key)
            if isinstance(value, _CONTAINER_TYPES):
                if id(value) in path_ids:
                    raise ValueError(
                        f"cyclic reference detected at path {child_path!r}"
                    )
                walk(value, child_path)
            else:
                out[child_path] = value
        path_ids.discard(id(container))
        path_objects.pop()

    walk(mapping, prefix)
    return out
