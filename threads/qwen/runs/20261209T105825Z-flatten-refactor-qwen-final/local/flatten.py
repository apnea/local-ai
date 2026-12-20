def flatten(mapping, prefix="", sep=".") -> dict:
    """Flatten a nested dict into a single-level dict with joined key paths."""
    if not isinstance(mapping, dict):
        raise TypeError(f"mapping must be a dict, got {type(mapping).__name__}")

    out = {}

    def walk(obj, path, ancestors):
        if isinstance(obj, dict):
            if not obj:
                return
            obj_id = id(obj)
            if obj_id in ancestors:
                raise ValueError("cyclic reference detected")
            ancestors = ancestors | {obj_id}
            for k, v in obj.items():
                key_str = str(k)
                new_path = f"{path}{sep}{key_str}" if path else key_str
                walk(v, new_path, ancestors)
        elif isinstance(obj, (list, tuple)):
            if not obj:
                return
            obj_id = id(obj)
            if obj_id in ancestors:
                raise ValueError("cyclic reference detected")
            ancestors = ancestors | {obj_id}
            for i, v in enumerate(obj):
                new_path = f"{path}{sep}{i}" if path else str(i)
                walk(v, new_path, ancestors)
        else:
            out[path] = obj

    if prefix:
        walk(mapping, prefix, frozenset())
    else:
        walk(mapping, "", frozenset())

    return out
