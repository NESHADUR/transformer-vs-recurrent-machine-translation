# -*- coding: utf-8 -*-
"""Small shared utilities: reproducibility, logging, timing, checkpoint I/O."""
from __future__ import annotations

import json
import os
import platform
import random
import subprocess
import sys
import time
from typing import Any, Dict, Optional


# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
def seed_everything(seed: int, deterministic: bool = False) -> None:
    """Seed every RNG used by the pipeline (python, numpy, torch, cuda)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        else:
            # Faster on fixed-size inputs, negligible effect on quality.
            torch.backends.cudnn.benchmark = True
    except Exception:
        pass


def get_device():
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def describe_device(device) -> str:
    import torch

    if device.type == "cuda":
        idx = device.index or 0
        name = torch.cuda.get_device_name(idx)
        total = torch.cuda.get_device_properties(idx).total_memory / (1024 ** 3)
        return f"cuda:{idx} · {name} · {total:.1f} GiB"
    return str(device)


# --------------------------------------------------------------------------- #
# Logging / serialisation
# --------------------------------------------------------------------------- #
class JsonlLogger:
    """Append-only JSON-lines logger (one record per training epoch)."""

    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self._fh = open(path, "a", encoding="utf-8")

    def log(self, **record: Any) -> None:
        self._fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._fh.flush()

    def close(self) -> None:
        try:
            self._fh.close()
        except Exception:
            pass


class Tee:
    """Duplicate stdout into a log file."""

    def __init__(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self._fh = open(path, "a", encoding="utf-8")
        self._stdout = sys.stdout

    def write(self, data: str) -> int:
        self._stdout.write(data)
        self._fh.write(data)
        return len(data)

    def flush(self) -> None:
        self._stdout.flush()
        self._fh.flush()

    def isatty(self) -> bool:
        return False

    def close(self) -> None:
        try:
            self._fh.close()
        except Exception:
            pass


def save_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def read_jsonl(path: str):
    if not os.path.exists(path):
        return []
    out = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def git_commit() -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            stderr=subprocess.DEVNULL,
        )
        return out.decode().strip()
    except Exception:
        return None


def environment_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "git_commit": git_commit(),
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda"] = torch.version.cuda
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        pass
    try:
        import spacy

        info["spacy"] = spacy.__version__
    except Exception:
        pass
    try:
        import sacrebleu

        info["sacrebleu"] = sacrebleu.__version__
    except Exception:
        pass
    return info


# --------------------------------------------------------------------------- #
# Misc
# --------------------------------------------------------------------------- #
class Timer:
    def __init__(self):
        self.t0 = time.time()

    def elapsed(self) -> float:
        return time.time() - self.t0

    def reset(self) -> None:
        self.t0 = time.time()

    def __enter__(self):
        self.reset()
        return self

    def __exit__(self, *exc):
        return False


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def human_int(n: int) -> str:
    return f"{n:,}"


def fmt_metric(value, nd: int = 2) -> str:
    """Format a metric that may legitimately be ``None`` (e.g. missing NLTK data)."""
    if value is None:
        return "n/a"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if number != number:  # NaN
        return "n/a"
    return f"{number:.{nd}f}"


def warn_missing_metric_dependencies() -> None:
    """Warn *before* training if METEOR/ROUGE cannot be computed later.

    Training does not need these packages, so this is a warning, not an error:
    the run is still valid and the metrics can be added afterwards with
    ``python -m mtlab.evaluate``.
    """
    missing = []
    try:
        import nltk  # noqa: F401
    except ImportError:
        missing.append(("METEOR", "pip install nltk && "
                                  "python -m nltk.downloader wordnet omw-1.4 punkt "
                                  "averaged_perceptron_tagger punkt_tab "
                                  "averaged_perceptron_tagger_eng"))
    try:
        import rouge_score  # noqa: F401
    except ImportError:
        missing.append(("ROUGE", "pip install rouge-score"))
    if missing:
        print("\n  ! WARNING: optional metric dependencies are missing.")
        for name, command in missing:
            print(f"    - {name} will be reported as 'n/a'.  Fix with: {command}")
        print("    Training is unaffected; you can add the metrics later with "
              "`python -m mtlab.evaluate --run <run dir>`.\n")


def autocast_ctx(enabled: bool):
    """Version-portable autocast context (torch >= 2.0 preferred)."""
    import torch

    try:
        return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=enabled)
    except Exception:  # pragma: no cover - very old torch
        return torch.cuda.amp.autocast(enabled=enabled)


def make_grad_scaler(enabled: bool):
    """Version-portable GradScaler that is always safe to call."""
    import torch

    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (TypeError, AttributeError):  # pragma: no cover
        return torch.cuda.amp.GradScaler(enabled=enabled)
