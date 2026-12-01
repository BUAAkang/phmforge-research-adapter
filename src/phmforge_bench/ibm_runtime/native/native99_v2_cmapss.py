"""Preserve the C-MAPSS MCP and identify incompatible prediction/label splits explicitly."""
import argparse
import asyncio
import hashlib
from pathlib import Path
import sys

from verified_phmforge import VerifiedForge


class SplitAwareForge(VerifiedForge):
    def __init__(self, data_root, output):
        super().__init__(data_root, output)
        self.splits = {}
        self.prediction_roles = {}
        self.label_roles = {}
        with next(self.root.glob("*/test.txt")).open("rb") as stream:
            self.test_sha = hashlib.file_digest(stream, "sha256").hexdigest()

    def call(self, tool, args):
        if tool == "verify_ground_truth" and all(isinstance(args.get(k), str) for k in ("predictions", "ground_truth")):
            prediction = self.prediction_roles.get(args["predictions"])
            target = self.label_roles.get(args["ground_truth"])
            if prediction and target:
                if prediction[0] != target[0]:
                    raise ValueError(f"Prediction split '{prediction[0]}' and label split '{target[0]}' differ. "
                                     "For development metrics, predict on the val handle with the same model and "
                                     "use file='val' labels. The external grader scores submitted test predictions.")
                args = {**args, "predictions": prediction[1], "ground_truth": target[1]}
        result = super().call(tool, args)
        if tool == "load_dataset" and result.get("data_path"):
            self.splits[result["data_path"]] = result.get("split") or args["split"]
        if tool in ("load_ground_truth", "predict_rul") and result.get("artifact"):
            path = result["artifact"]
            if tool == "load_ground_truth":
                mapping = self.label_roles
                role = result.get("split")
            else:
                mapping = self.prediction_roles
                role = "test" if result.get("input_sha256") == self.test_sha else self.splits.get(args.get("test_data"))
            if role:
                mapping[path] = mapping[Path(path).name] = role, path
        return result


def main():
    implementation = sys.argv.pop(1)
    if implementation == "cmapss":
        import phmforge_cmapss_mcp20261119 as baseline
        baseline.VerifiedForge = SplitAwareForge
        parser = argparse.ArgumentParser()
        for arg in ("data", "output", "trace", "catalog"):
            parser.add_argument("--"+arg, required=True, type=Path)
        asyncio.run(baseline.serve(parser.parse_args()))
    else:
        import phmforge_cmapss_variants_mcp20261119 as variants
        variants.VerifiedForge = SplitAwareForge
        if implementation == "cmapss_scope":
            import phmforge_pdm_scope_mcp20261119 as baseline
        elif implementation == "cmapss_variants":
            baseline = variants
        else:
            raise ValueError(f"Unknown C-MAPSS backend {implementation}")
        baseline.main()


if __name__ == "__main__":
    main()
