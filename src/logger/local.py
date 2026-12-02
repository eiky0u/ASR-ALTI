import json

from src.utils.io_utils import ROOT_PATH


class LocalWriter:
    def __init__(self, logger, project_config, run_name, **kwargs):
        self.path = ROOT_PATH / project_config["trainer"]["save_dir"] / run_name / "scalars.jsonl"
        self.step = 0
        self.mode = "train"

    def set_step(self, step, mode="train"):
        self.step = step
        self.mode = mode

    def add_scalar(self, name, value):
        record = {"step": self.step, "split": self.mode, "name": name, "value": float(value)}
        with self.path.open("a", encoding="utf-8") as output:
            output.write(json.dumps(record) + "\n")

    def add_checkpoint(self, checkpoint_path, save_dir):
        pass
