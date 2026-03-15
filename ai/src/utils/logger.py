"""
src/utils/logger.py
SafeGuard AI — Structured JSON Logger

Log training for each epoch into separate JSON files,
while simultaneously streaming the logs to the console with clear colors.
"""

import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

# ─── ANSI Color codes ──────────────────────────────────────
RESET   = "\033[0m"
BOLD    = "\033[1m"
RED     = "\033[91m"
GREEN   = "\033[92m"
YELLOW  = "\033[93m"
BLUE    = "\033[94m"
MAGENTA = "\033[95m"
CYAN    = "\033[96m"
WHITE   = "\033[97m"
GRAY    = "\033[90m"


class ColorFormatter(logging.Formatter):
    """Console formatter with colors based on log levels."""

    LEVEL_COLORS = {
        logging.DEBUG:    GRAY   + "[DEBUG]"   + RESET,
        logging.INFO:     CYAN   + "[INFO] "   + RESET,
        logging.WARNING:  YELLOW + "[WARN] "   + RESET,
        logging.ERROR:    RED    + "[ERROR]"   + RESET,
        logging.CRITICAL: RED + BOLD + "[CRIT] " + RESET,
    }

    def format(self, record: logging.LogRecord) -> str:
        level_tag = self.LEVEL_COLORS.get(record.levelno, "[?????]")
        ts = datetime.fromtimestamp(record.created).strftime("%H:%M:%S")
        name = GRAY + f"[{record.name:<20}]" + RESET
        msg = record.getMessage()
        return f"{GRAY}{ts}{RESET} {level_tag} {name} {msg}"


class JSONFileHandler(logging.Handler):
    """
    A handler that writes each log record to a **.jsonl** file (JSON Lines).
    Each line is an independent JSON object, making it easy to parse later.
    """

    def __init__(self, filepath: str):
        super().__init__()
        self.filepath = Path(filepath)
        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self.filepath, "a", encoding="utf-8")

    def emit(self, record: logging.LogRecord) -> None:
        entry = {
            "timestamp": datetime.fromtimestamp(record.created).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        # Add extra fields if available.
        for key in vars(record):
            if key not in (
                "args", "asctime", "created", "exc_info", "exc_text",
                "filename", "funcName", "id", "levelname", "levelno",
                "lineno", "module", "msecs", "message", "msg", "name",
                "pathname", "process", "processName", "relativeCreated",
                "stack_info", "thread", "threadName",
            ):
                entry[key] = getattr(record, key)

        try:
            self._file.write(json.dumps(entry, ensure_ascii=False) + "\n")
            self._file.flush()
        except Exception:
            self.handleError(record)

    def close(self) -> None:
        self._file.close()
        super().close()


def get_logger(
    name: str,
    log_dir: Optional[str] = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """
    Initialize a logger with:

    StreamHandler** (colored console output)
    JSONFileHandler** (if log_dir is provided)

    Args:

    name: Logger name (usually the module’s __name__)
    log_dir: Directory to store log files. `None` = console logging only.
    level: Default log level.

    Returns:

    A configured logging.Logger instance.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Avoid adding duplicate handlers when the function is called multiple times.
    if logger.handlers:
        return logger

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(ColorFormatter())
    logger.addHandler(console_handler)

    # File handler (JSON Lines)
    if log_dir:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = Path(log_dir) / f"run_{run_id}.jsonl"
        file_handler = JSONFileHandler(str(log_path))
        file_handler.setLevel(level)
        logger.addHandler(file_handler)

    logger.propagate = False
    return logger


# ─── Training Epoch Logger ────────────────────────────────

class EpochLogger:
    """
    Write training results for each epoch to separate JSON files,
    with a structure that is easy to read and easy to load later for plotting charts.

    File output: logs/training/epochs_YYYYMMDD_HHMMSS.json
    Format:
    {
        "project": "SafeGuard_AI",
        "run_id": "20250315_143000",
        "started_at": "...",
        "config_snapshot": {...},
        "epochs": [
            {
                "epoch": 1,
                "timestamp": "...",
                "duration_sec": 120.5,
                "train": {"loss": 0.45, "accuracy": 0.78, ...},
                "val":   {"loss": 0.38, "accuracy": 0.83, "auc_roc": 0.91, ...},
                "lr": 1e-4,
                "best_metric": "auc_roc",
                "is_best": true
            },
            ...
        ]
    }
    """

    def __init__(
        self,
        log_dir: str,
        project_name: str,
        config_snapshot: Optional[Dict[str, Any]] = None,
    ):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_path = self.log_dir / f"epochs_{self.run_id}.json"
        self.logger = get_logger("EpochLogger", log_dir=str(log_dir))

        self._data: Dict[str, Any] = {
            "project": project_name,
            "run_id": self.run_id,
            "started_at": datetime.now().isoformat(),
            "config_snapshot": config_snapshot or {},
            "epochs": [],
        }
        self._epoch_start_time: float = 0.0
        self._save()

        self.logger.info(
            f"{GREEN}EpochLogger initialized{RESET} -> {CYAN}{self.log_path}{RESET}"
        )

    def start_epoch(self, epoch: int) -> None:
        """Call at the beginning of each epoch to start measuring time.."""
        self._epoch_start_time = time.time()
        self.logger.info(
            f"{BOLD}{'─'*60}{RESET}\n"
            f"    {MAGENTA}EPOCH {epoch:03d}{RESET} started"
        )

    def end_epoch(
        self,
        epoch: int,
        train_metrics: Dict[str, float],
        val_metrics: Dict[str, float],
        lr: float,
        best_metric: str = "auc_roc",
    ) -> bool:
        """
        Call at the end of each epoch to save the results.

        Returns:
            True if this is the best epoch (according to best_metric).
        """
        duration = time.time() - self._epoch_start_time

        # Check best
        prev_best = max(
            (e["val"].get(best_metric, 0.0) for e in self._data["epochs"]),
            default=0.0,
        )
        current_val = val_metrics.get(best_metric, 0.0)
        is_best = current_val > prev_best

        record = {
            "epoch": epoch,
            "timestamp": datetime.now().isoformat(),
            "duration_sec": round(duration, 2),
            "train": {k: round(float(v), 6) for k, v in train_metrics.items()},
            "val":   {k: round(float(v), 6) for k, v in val_metrics.items()},
            "lr": lr,
            "best_metric": best_metric,
            "is_best": is_best,
        }
        self._data["epochs"].append(record)
        self._save()

        # Console summary
        self._print_epoch_summary(epoch, train_metrics, val_metrics, lr, duration, is_best)
        return is_best

    def finalize(self, test_metrics: Optional[Dict[str, float]] = None) -> None:
        """Call when training finishes to save the test results (if available)."""
        self._data["finished_at"] = datetime.now().isoformat()
        self._data["total_epochs"] = len(self._data["epochs"])
        if test_metrics:
            self._data["test_results"] = {
                k: round(float(v), 6) for k, v in test_metrics.items()
            }
        self._save()

        best_epochs = [e for e in self._data["epochs"] if e["is_best"]]
        best = best_epochs[-1] if best_epochs else {}
        self.logger.info(
            f"\n{GREEN}{'═'*60}{RESET}\n"
            f"    {BOLD}Training Complete!{RESET}\n"
            f"    Best epoch : {CYAN}{best.get('epoch', 'N/A')}{RESET}\n"
            f"    Best AUC   : {GREEN}{best.get('val', {}).get('auc_roc', 'N/A')}{RESET}\n"
            f"    Log saved  : {CYAN}{self.log_path}{RESET}\n"
            f"{GREEN}{'═'*60}{RESET}"
        )

    def _save(self) -> None:
        with open(self.log_path, "w", encoding="utf-8") as f:
            json.dump(self._data, f, indent=2, ensure_ascii=False)

    def _print_epoch_summary(
        self,
        epoch: int,
        train: Dict[str, float],
        val: Dict[str, float],
        lr: float,
        duration: float,
        is_best: bool,
    ) -> None:
        best_tag = f"  {GREEN} NEW BEST{RESET}" if is_best else ""
        lines = [
            f"{BOLD}EPOCH {epoch:03d}{RESET} | "
            f"Duration: {CYAN}{duration:.1f}s{RESET} | "
            f"LR: {GRAY}{lr:.2e}{RESET}{best_tag}",
            f"  {YELLOW}Train{RESET} ->  "
            + "  ".join(f"{k}: {WHITE}{v:.4f}{RESET}" for k, v in train.items()),
            f"  {BLUE}Val  {RESET} ->  "
            + "  ".join(f"{k}: {WHITE}{v:.4f}{RESET}" for k, v in val.items()),
        ]
        self.logger.info("\n".join(lines))