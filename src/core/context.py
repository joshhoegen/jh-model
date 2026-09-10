from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ExperimentContext:
    root: Path
    manifest: Path
    config: dict

    @property
    def name(self):
        return self.config["experiment"]["name"]

    @property
    def output(self):
        return self.root / "outputs" / self.name

    @property
    def checkpoints(self):
        return self.output / "checkpoints"

    @property
    def final(self):
        return self.output / "final"

    @property
    def validation(self):
        return self.output / "validation"

    @property
    def analysis(self):
        return self.output / "analysis"

    @property
    def diagnostics(self):
        return self.output / "diagnostics"

    @property
    def logs(self):
        return self.output / "logs"
