"""Portable IBM PHMForge-99 research edition. Runtime inputs and evaluator are separate."""
import argparse
import asyncio
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from urllib.request import urlopen
from zipfile import ZipFile

from .ibm99_scoring import grade, strict_chat_answer

PACKAGE = Path(__file__).resolve().parent
RUNTIME = PACKAGE / "ibm_runtime"
MANIFEST = PACKAGE / "resources/ibm99.json"
DEMO = RUNTIME / "demo"


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def resolve(value, episode):
    for tag, directory in (("@episode", episode), ("@assets", episode / "inputs"), ("@runtime", RUNTIME)):
        if value == tag or value.startswith(tag + "/"):
            return str(directory / value[len(tag):].lstrip("/"))
    return value


def bind(value, episode):
    if isinstance(value, dict):
        return {k: bind(v, episode) for k, v in value.items()}
    if isinstance(value, list):
        return [bind(v, episode) for v in value]
    return resolve(value, episode) if isinstance(value, str) else value


def materialize(source, target, expected):
    target.parent.mkdir(parents=True, exist_ok=True)
    with source, target.open("xb") as output:
        shutil.copyfileobj(source, output)
    if sha(target) != expected:
        raise ValueError(f"SHA-256 mismatch for {target.name}")


def fetch_objects(index, store, pack, download):
    archive = store.enter_context(ZipFile(pack)) if pack else None
    def get(name):
        digest = index["assets"][name]
        if (DEMO / digest).is_file():
            return (DEMO / digest).open("rb")
        if archive:
            return archive.open("objects/" + digest)
        url = index["downloads"].get(digest)
        if download and url and urlsplit(url).netloc == "huggingface.co":
            return urlopen(url, timeout=90)
        raise FileNotFoundError(f"{name} needs the v0.9 inputs bundle. Supply --inputs FILE.")
    return get


def prepare(index, tid, root, pack=None, download=False):
    task = index["tasks"][tid]
    root = root.resolve()
    if root.exists():
        raise FileExistsError(f"Use a new episode directory: {root}")
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".phmforge-", dir=root.parent) as scratch, ExitStack() as stack:
        stage = Path(scratch) / "episode"
        stage.mkdir(mode=0o700)
        (stage / "scratch").mkdir()
        (stage / "backend_artifacts").mkdir()
        get = fetch_objects(index, stack, pack, download)
        for name in task["assets"]:
            materialize(get(name), stage / "inputs" / name, index["assets"][name])
        for name, spec in task["episode_files"].items():
            dest = stage / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if "template" in spec:
                write(dest, bind(spec["template"], root))
            else:
                os.link(stage / "inputs" / spec["file"], dest)
        (stage / "prompt.txt").write_text(task["prompt"])
        write(stage / "r1_tools.json", task["config"])
        write(stage / "episode.json", {"task": tid, "edition": index["edition"], "ibm_revision": index["ibm_revision"]})
        stage.rename(root)
    return root


def contract(index, tid, path):
    with ZipFile(path) as archive:
        raw = archive.read(tid + ".json")
    if hashlib.sha256(raw).hexdigest() != index["graders"][tid]:
        raise ValueError("Evaluator contract differs from the pinned edition")
    return json.loads(raw)


def score_answer(rules, task, answer, episode):
    # The comparison accepts a flat ID map only for an explicitly declared single-output task.
    batch = rules.get("batch")
    if (batch and not batch.get("receipt_only") and not rules["fields"]
            and "A complete predictions object mapping string IDs to values is also accepted." in task["prompt"]
            and isinstance(answer, dict) and answer and not {"predictions", "prediction_artifact"} & answer.keys()
            and answer.keys() == set(batch["ids"])):
        answer = {"predictions": answer}
    return grade(rules, answer, episode)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list")
    show = commands.add_parser("show")
    show.add_argument("task")
    prep = commands.add_parser("prepare")
    prep.add_argument("task")
    prep.add_argument("--episode", type=Path, required=True)
    prep.add_argument("--inputs", type=Path)
    prep.add_argument("--download", action="store_true", help="Allow pinned publisher files from Hugging Face")
    for name in ("check", "serve", "call", "run", "react", "score"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--episode", required=True, type=Path)
        if name in ("check", "serve", "call", "run", "react"):
            cmd.add_argument("--tools", choices=("original", "two", "three"), default="three",
                             help="Base research MCP / add RUL and bearing / also add trend")
        if name == "call":
            cmd.add_argument("tool")
            cmd.add_argument("--arguments", type=json.loads, default={})
        if name == "score":
            cmd.add_argument("--evaluator", type=Path, required=True)
            cmd.add_argument("--answer", type=Path, required=True)
        if name in ("run", "react"):
            cmd.add_argument("--base-url", required=True)
            cmd.add_argument("--model", required=True)
            cmd.add_argument("--key-file", type=Path)
            cmd.add_argument("--ca", type=Path)
        if name == "run":
            cmd.add_argument("--steps", type=int, default=32)
            cmd.add_argument("--max-tokens", type=int, default=2048)
    args = parser.parse_args(argv)
    index = read(MANIFEST)
    if args.command == "list":
        for tid, task in index["tasks"].items():
            print(tid, task["dataset"], task["scope"], sep="\t")
        return
    if args.command in ("show", "prepare"):
        if args.task not in index["tasks"]:
            parser.error("Unknown task ID")
        item = index["tasks"][args.task]
        if args.command == "show":
            print(item["prompt"])
            print("\nTools:", ", ".join(t["function"]["name"] for t in index["catalogs"][item["catalog"]]) or "none")
        else:
            print(prepare(index, args.task, args.episode, args.inputs, args.download))
        return
    episode = args.episode.resolve()
    meta = read(episode / "episode.json")
    tid = meta["task"]
    if meta["edition"] != index["edition"] or meta["ibm_revision"] != index["ibm_revision"]:
        raise ValueError("Prepare this episode with the installed edition")
    if args.command == "score":
        result = score_answer(contract(index, tid, args.evaluator), index["tasks"][tid],
                              strict_chat_answer(args.answer.read_text()), episode)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return
    from .ibm99_mcp import dispatch
    asyncio.run(dispatch(index, tid, episode, args))


if __name__ == "__main__":
    main()
