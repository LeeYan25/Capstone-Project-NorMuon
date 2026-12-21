"""Report section 4. Train NorMuon using the original quintic or the classical cubic."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from launch import launch

cases = {
    f"{prefix}{k}": dict(variant="normuon", method=method, steps=k, lr=.6, weight_decay=.1)
    for prefix, method in [("J", "jordan"), ("C", "cubic")]
    for k in (3, 5, 10, 20)
}

if __name__ == "__main__":
    launch(__file__, cases, 1000)
