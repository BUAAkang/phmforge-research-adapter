"""Public MCP artifact naming and input lookup."""
FILENAME = r"predictions_[0-9a-f]{12}\.json"

def pack_path(data, split):
    paths = list(data.glob(f"*/{split}.npz")) + list(data.glob(f"{split}.npz"))
    if len(paths) != 1:
        raise ValueError(f"Expected exactly one staged {split} array in {data}")
    return paths[0]
