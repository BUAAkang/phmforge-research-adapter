"""Add the script directory for both direct Python and the native Codex runpy transport."""
from pathlib import Path
import runpy
import sys


def install(actor):
    original=actor.stage_backend
    def stage(case,attempt):
        cmd=original(case,attempt)
        if (attempt/"tabular_input.json").is_file():
            assert Path(cmd[2]).name=="tabular_access.py"
            cmd=[*cmd[:2],str(Path(__file__).resolve()),*cmd[2:]]
        return cmd
    actor.stage_backend=stage
    return actor


if __name__=="__main__":
    sys.argv=sys.argv[1:]
    script=Path(sys.argv[0]).resolve()
    assert script==Path(__file__).resolve().with_name("tabular_access.py")
    sys.path.insert(0,str(script.parent))
    runpy.run_path(str(script),run_name="__main__")
