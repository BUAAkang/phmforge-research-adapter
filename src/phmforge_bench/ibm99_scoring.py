"""Shared strict file format and external scorer. No model or paid dependencies."""

import csv
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

HANDLE = re.compile(r"predictions_[0-9a-f]{12}\.json")
csv.field_size_limit(2**29)


def strict(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("duplicate JSON key")
        out[key] = value
    return out


def invalid_constant(value):
    raise ValueError(f"invalid JSON number {value}")


def strict_chat_answer(content):
    """Use the same JSON-key rules for a chat completion and an answer file."""
    text = content.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    try:
        result = json.loads(
            text, object_pairs_hook=strict, parse_constant=invalid_constant
        )
    except (TypeError, ValueError):
        return None
    return result if isinstance(result, dict) else None


def read(path):
    return json.loads(
        Path(path).read_bytes(),
        object_pairs_hook=strict,
        parse_constant=invalid_constant,
    )


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n"
    )


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as out:
        w = csv.DictWriter(out, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def finite(v):
    return type(v) in (int, float) and math.isfinite(v)


def same(a, b):
    if finite(a) and finite(b):
        return a == b
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def prediction_map(data, identity, value):
    if isinstance(data, dict):
        return data
    if not isinstance(data, list):
        raise ValueError(
            "predictions require a complete row map or registered artifact"
        )
    out = {}
    for row in data:
        ids = [k for k in (identity, "row_id", "sample_id", "unit_id") if k in row]
        if (
            not ids
            or type(row[ids[0]]) not in (str, int)
            or len({str(row[k]) for k in ids}) != 1
        ):
            raise ValueError("missing or conflicting row identity")
        key = str(row[ids[0]])
        if value not in row or key in out:
            raise ValueError("missing prediction or repeated row")
        out[key] = row[value]
    return out


def registered(answer, spec, attempt):
    """Only an explicit artifact from this episode, matching bound public test bytes."""
    given = [
        answer[k]
        for k in ("prediction_artifact", "predictions")
        if isinstance(answer.get(k), str)
    ]
    if len(set(given)) != 1 or attempt is None:
        raise ValueError("an unambiguous episode handle is required")
    handle = given[0]
    legacy = re.fullmatch(
        r"Predictions artifact available at:\s*(/[^\s]+/backend_artifacts/predictions_[0-9a-f]{12}\.json)\s+containing (\d+) predictions for all test rows in [\w -]+(?:\([0-9-]+\))?",
        handle.strip(),
    )
    if legacy:
        if int(legacy[2]) != len(spec["ids"]):
            raise ValueError("declared artifact count differs from test inputs")
        handle = legacy[1]
    name = Path(handle).name
    if not HANDLE.fullmatch(name):
        raise ValueError("invalid prediction handle")
    root = Path(attempt) / "backend_artifacts"
    local = root / spec.get("artifact_dir", "") / name
    if (
        not local.is_file()
        or local.is_symlink()
        or (Path(handle).name != handle and not Path(handle).is_absolute())
    ):
        raise ValueError("unknown episode handle")
    trace = Path(attempt) / "mcp_calls.jsonl"
    matches = []
    if trace.is_file():
        for line in trace.read_bytes().splitlines():
            event = json.loads(line)
            res = event.get("result") or {}
            if (
                isinstance(res, dict)
                and event.get("ok")
                and res.get("prediction_artifact") == name
                and (name == handle or res.get("artifact") == handle)
                and res.get("input_sha256") == spec["input_sha"]
            ):
                matches.append(res)
    ledger = local.parent / "submission_handles.jsonl"
    ledger_ok = False
    if ledger.is_file() and not ledger.is_symlink():
        entries = [json.loads(line) for line in ledger.read_bytes().splitlines()]
        ledger_ok = {e["input_sha256"] for e in entries if e["name"] == name} == {
            spec["input_sha"]
        }
    if not matches and not (ledger_ok and name == handle):
        raise ValueError("no registration for this episode and test input")
    raw = read(local)
    if raw.get("input_sha256") != spec["input_sha"]:
        raise ValueError("artifact input digest differs from current test split")
    records = prediction_map(raw["predictions"], spec["identity"], spec["value"])
    if set(records) != set(spec["ids"]):
        raise ValueError("artifact row identities differ from test inputs")
    return records


def grade(contract, answer, attempt=None):
    if not isinstance(answer, dict) or not answer:
        missing = dict.fromkeys(contract["fields"], False)
        if contract.get("batch"):
            missing["predictions"] = False
        return {"pass": False, "fields": missing, "status": "missing_or_invalid_answer"}
    verdict, detail = {}, {}
    batch = contract.get("batch")
    values = {}
    if batch:
        try:
            inline = isinstance(answer.get("predictions"), (dict, list))
            if (
                batch.get("receipt_only")
                or not inline
                or "prediction_artifact" in answer
            ):
                values = registered(answer, batch, attempt)
                if (
                    inline
                    and prediction_map(
                        answer["predictions"], batch["identity"], batch["value"]
                    )
                    != values
                ):
                    raise ValueError("conflicting inline and artifact predictions")
            else:
                values = prediction_map(
                    answer["predictions"], batch["identity"], batch["value"]
                )
            if set(values) != set(batch["ids"]):
                raise ValueError("test IDs must match exactly")
            if batch["metric"] == "accuracy":
                if any(
                    type(v) not in (str, int) or not str(v).strip()
                    for v in values.values()
                ):
                    raise ValueError("invalid fault class code")
                accuracy = sum(
                    str(values[k]) == v for k, v in batch["gold"].items()
                ) / len(values)
                detail["accuracy"] = accuracy
                counts = Counter((v, str(values[i])) for i, v in batch["gold"].items())
                labels = sorted(
                    set(batch["classes"]) | {str(v) for v in values.values()}
                )
                # Sparse matrix also handles many distinct wrong guesses without quadratic memory use.
                matrix = {a: {} for a in labels}
                for (a, b), n in counts.items():
                    matrix[a][b] = n
                detail["confusion_true_by_pred"] = matrix
                actual_count = Counter(batch["gold"].values())
                predicted_count = Counter(str(v) for v in values.values())
                rates = {}
                for label in labels:
                    tp = counts[label, label]
                    ntrue = actual_count[label]
                    npred = predicted_count[label]
                    rates[label] = {
                        "support": ntrue,
                        "precision": tp / npred if npred else None,
                        "recall": tp / ntrue if ntrue else None,
                        "f1": 2 * tp / (ntrue + npred) if ntrue + npred else None,
                    }
                detail["per_class"] = rates
                verdict["predictions"] = accuracy >= batch["min"]
            else:
                if not all(finite(v) and v >= 0 for v in values.values()) or (
                    batch.get("percent") and any(v > 100 for v in values.values())
                ):
                    raise ValueError(
                        "RUL must be finite, nonnegative and in the stated units"
                    )
                if batch["metric"] == "mae_rmse":
                    errors = [values[k] - t for k, t in batch["gold"].items()]
                    mae = math.fsum(map(abs, errors)) / len(errors)
                    rmse = math.sqrt(math.fsum(e * e for e in errors) / len(errors))
                    detail.update(mae=mae, rmse=rmse)
                    verdict["predictions"] = (
                        mae <= batch["mae"] and rmse <= batch["rmse"]
                    )
                else:
                    verdict["predictions"] = True
            for column, groups in batch.get("groupings", {}).items():
                members = {}
                for i, name in groups.items():
                    members.setdefault(name, []).append(i)
                grouped = {}
                for name, ids in members.items():
                    if batch["metric"] == "accuracy":
                        grouped[name] = {
                            "rows": len(ids),
                            "accuracy": sum(
                                str(values[i]) == batch["gold"][i] for i in ids
                            )
                            / len(ids),
                        }
                    else:
                        errors = [values[i] - batch["gold"][i] for i in ids]
                        grouped[name] = {
                            "rows": len(ids),
                            "mae": math.fsum(map(abs, errors)) / len(ids),
                            "rmse": math.sqrt(
                                math.fsum(e * e for e in errors) / len(ids)
                            ),
                        }
                detail["by_" + column] = grouped
        except (ValueError, KeyError, TypeError, OverflowError, AttributeError) as exc:
            values = {}
            verdict["predictions"] = False
            detail["batch_error"] = str(exc)
    for key, rule in contract["fields"].items():
        kind = rule["kind"]
        if key not in answer:
            verdict[key] = False
            continue
        v = answer[key]
        expected = rule.get("expected")
        try:
            if kind == "num":
                ok = (
                    finite(v)
                    and abs(v - expected) <= rule["tol"] + 1e-12
                    and (not rule.get("nonnegative") or v >= 0)
                )
            elif kind == "exact":
                ok = same(v, expected)
            elif kind == "cat":
                ok = isinstance(v, str) and v.strip().casefold() == expected.casefold()
            elif kind == "set":
                ok = (
                    isinstance(v, list) and all(type(x) is type(expected[0]) for x in v)
                    if expected
                    else isinstance(v, list) and not v
                )
                ok = ok and len(v) == len(expected) and set(v) == set(expected)
            elif kind == "top":
                k = rule["count"]
                ok = (
                    len(values) >= k
                    and isinstance(v, list)
                    and len(v) == len(set(v)) == k
                    and all(isinstance(i, str) and i in values for i in v)
                    and [values[i] for i in v] == sorted(values.values())[:k]
                )
            elif kind == "alert":
                ok = (
                    bool(values)
                    and isinstance(v, list)
                    and len(v) == len(set(v))
                    and set(v) == {i for i, x in values.items() if x < rule["below"]}
                )
            elif kind == "examples":
                ok = (
                    bool(values)
                    and isinstance(v, dict)
                    and set(v) == set(rule["ids"])
                    and all(
                        type(v[i]) in (int, str) and str(v[i]) == str(values[i])
                        for i in v
                    )
                )
            elif kind == "minimum":
                ok = (
                    bool(values)
                    and isinstance(v, str)
                    and v in values
                    and values[v] == min(values.values())
                )
            elif kind == "counts":
                ok = bool(values) and same(
                    v, dict(Counter(str(x) for x in values.values()))
                )
            elif kind == "below_count":
                ok = bool(values) and same(
                    v, sum(x < rule["below"] for x in values.values())
                )
            else:
                raise RuntimeError(f"unknown criterion {kind}")
            verdict[key] = bool(ok)
        except (KeyError, TypeError, ValueError):
            verdict[key] = False
    ok = bool(verdict) and all(verdict.values())
    return {
        "pass": ok,
        "fields": verdict,
        "measurements": detail,
        "status": "pass" if ok else "fail",
    }
