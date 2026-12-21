"""Shared CSV and metadata writer."""
import csv
import json
from pathlib import Path


def save_tables(output, rows, tensors=None, config=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if rows:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        with (output / "results.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    if tensors is not None:
        import torch
        torch.save(tensors, output / "results.pt")
    if config is not None:
        (output / "config.json").write_text(json.dumps(config, indent=2, default=str))


