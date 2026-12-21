"""Offline integration test with synthetic logits in a temporary directory."""
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
import pandas as pd
import torch
import forecast
from evaluate import evaluate


class Dummy:
    device = torch.device("cpu")

    def __init__(self):
        self.model = self
        self.tokenizer = self

    def encode(self, text):
        return list(text.encode())

    def forward(self, tokens):
        return torch.zeros(len(tokens), 256)


if __name__ == "__main__":
    torch.set_num_threads(1)
    labels = pd.read_csv(forecast.ROOT / "data/labels.csv").set_index("id")
    assert len(labels) == 80640 and labels.index.is_unique
    assert labels.loc["war-255-290-8","y"] == 0
    assert labels.loc["war-255-290-9","y"] == 1
    assert labels.loc["war-145-150-2","first_year"] == 1932
    assert labels.ongoing.sum() == 0
    answers = forecast.score(Dummy(), [("sample", "question", 0, "Answer:", " Yes", " No")], 1)
    assert abs(answers[0][0] - 4 * torch.log(torch.tensor(1/256)).item()) < 1e-5
    with TemporaryDirectory() as folder:
        for rank in range(2):
            args = Namespace(output=folder, rank=rank, shards=2, limit=512, batch=32)
            forecast.run(args, Dummy)
            forecast.run(args, lambda: 1/0)
        evaluate(Path(folder))
        assert len(pd.read_csv(Path(folder)/"predictions.csv")) == 512
    print("OK")
