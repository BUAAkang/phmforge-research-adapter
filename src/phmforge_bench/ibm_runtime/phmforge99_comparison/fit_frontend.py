"""Load a pinned set of training implementations before starting the unmodified research MCP."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys


def loaded_training_module(filename):
    dest = Path(os.environ["PHM_EPISODE_FIT_LOADS"])
    path = Path(filename).resolve()
    with path.open("rb") as src:
        digest = hashlib.file_digest(src, "sha256").hexdigest()
    with dest.open("a") as log:
        print(json.dumps({"path": str(path), "sha256": digest}), file=log)


if __name__ == "__main__":
    module_dir, episode = map(Path, sys.argv[1:3])
    os.environ["PHM_EPISODE_FIT_LOADS"] = str(episode / "ACTUAL_TRAINING_MODULES.jsonl")
    sys.path.insert(0, str(module_dir))
    sys.path.insert(1, str(Path(__file__).resolve().parent))
    sys.argv = sys.argv[3:]
    for index, word in enumerate(sys.argv):
        if word.endswith(".py") and (module_dir / Path(word).name).is_file():
            sys.argv[index] = str(module_dir / Path(word).name)
    runpy.run_path(sys.argv[0], run_name="__main__")
