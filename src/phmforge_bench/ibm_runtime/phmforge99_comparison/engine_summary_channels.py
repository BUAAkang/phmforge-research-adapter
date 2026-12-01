"""Resolve public report spellings without changing engine measurements or computations."""
from pathlib import Path
import re


def channel_key(text):
    words = re.findall(r"[a-z0-9]+", text.casefold())
    return tuple("temperature" if word == "temp" else word for word in words)


def install(actor):
    original = actor.stage_backend

    def stage(case, attempt):
        command = original(case, attempt)
        assert case["backend"] == "engine_summary"
        modules = [i for i, x in enumerate(command) if Path(x).name == "phmforge_engine_summary_mcp20261119.py"]
        index, = modules
        command[index] = str(Path(__file__).resolve())
        return command

    actor.stage_backend = stage
    return actor


def serve():
    import phmforge_engine_summary_mcp20261119 as engine

    class PublicNames(engine.SummaryTools):
        def __init__(self, data):
            super().__init__(data)
            self.by_name = {channel_key(r["channel"]): r["channel"] for r in self.records}
            assert len(self.by_name) == len(self.records)

        def analyze_engine_signals(self, channels: list[str] | None = None) -> dict:
            """Read report channels and recompute endpoint differences. Omit channels for every channel. Names accept spaces, hyphens, underscores, letter case, and either Temp or temperature."""
            if channels is None:
                return super().analyze_engine_signals()
            names = [self.by_name.get(channel_key(name)) for name in channels]
            if not names or None in names or len(set(names)) != len(names):
                raise ValueError("Choose distinct channels from: " + ", ".join(self.by_name.values()))
            return super().analyze_engine_signals(names)

        def detect_degradation_trend(self, channels: list[str] | None = None) -> dict:
            """Summarize directions and total endpoint changes. Omit channels for all reported changes. Names accept spaces, hyphens, underscores, letter case, and either Temp or temperature."""
            return super().detect_degradation_trend(channels)

    engine.SummaryTools = PublicNames
    engine.main()


if __name__ == "__main__":
    serve()
