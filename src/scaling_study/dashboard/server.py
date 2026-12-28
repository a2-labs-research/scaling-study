#!/usr/bin/env python3
"""Zero-dependency live web monitoring dashboard server for scaling-study ML runs."""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import sys
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse


STALLED_THRESHOLD_SEC = 180.0
MAX_DISCOVERY_DEPTH = 4


def sanitize_value(obj: Any) -> Any:
    """Recursively replace non-finite floats (NaN, Inf, -Inf) with None."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: sanitize_value(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_value(v) for v in obj]
    return obj


def safe_json_dumps(payload: Any) -> bytes:
    """Serialize payload to strict RFC 8259 UTF-8 JSON bytes."""
    return json.dumps(sanitize_value(payload), allow_nan=False).encode("utf-8")


def read_json_safe(path: Path) -> Any:
    """Read and sanitize a JSON file, returning None on missing or malformed files."""
    try:
        if not path.is_file():
            return None
        with path.open("r", encoding="utf-8", errors="replace") as f:
            data = json.load(f)
        return sanitize_value(data)
    except (OSError, json.JSONDecodeError, ValueError):
        return None


def parse_telemetry_jsonl(path: Path) -> dict[str, Any]:
    """Parse a live-growing telemetry.jsonl file, skipping partial/malformed lines."""
    header: dict[str, Any] | None = None
    train_steps: list[dict[str, Any]] = []
    val_evals: list[dict[str, Any]] = []
    summary: dict[str, Any] | None = None
    malformed_lines = 0

    stat = path.stat()
    mtime = stat.st_mtime
    size_bytes = stat.st_size

    with path.open("r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                malformed_lines += 1
                continue
            if not isinstance(rec, dict):
                malformed_lines += 1
                continue

            rec = sanitize_value(rec)
            event = rec.get("event")
            if event == "run_start":
                header = rec
            elif event == "train_step":
                train_steps.append(rec)
            elif event == "val_eval":
                val_evals.append(rec)
            elif event == "run_end":
                summary = rec

    return {
        "header": header,
        "train_steps": train_steps,
        "val_evals": val_evals,
        "summary": summary,
        "malformed_lines": malformed_lines,
        "mtime": mtime,
        "size_bytes": size_bytes,
    }


def _finite_number(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)) and math.isfinite(val):
        return float(val)
    return None


def _compute_run_status(summary: dict[str, Any] | None, mtime: float, now: float) -> str:
    if summary is not None:
        return "completed"
    if (now - mtime) < STALLED_THRESHOLD_SEC:
        return "running"
    return "stalled"


def _compute_best_val_loss(
    val_evals: list[dict[str, Any]], summary: dict[str, Any] | None
) -> float | None:
    candidates: list[float] = []
    for ev in val_evals:
        vl = _finite_number(ev.get("val_loss"))
        if vl is not None:
            candidates.append(vl)
    if summary is not None:
        svl = _finite_number(summary.get("best_val_loss"))
        if svl is not None:
            candidates.append(svl)
    return min(candidates) if candidates else None


def _compute_progress_and_eta(
    status: str,
    target_flops: float | None,
    flops_cumulative: float | None,
    wall_clock_sec: float | None,
) -> tuple[float | None, float | None]:
    if status == "completed":
        return 100.0, 0.0
    if target_flops is None or target_flops <= 0 or flops_cumulative is None or flops_cumulative < 0:
        return None, None

    progress_pct = min(100.0, (flops_cumulative / target_flops) * 100.0)
    if flops_cumulative > 0 and wall_clock_sec is not None and wall_clock_sec > 0:
        remaining = max(0.0, target_flops - flops_cumulative)
        rate = flops_cumulative / wall_clock_sec
        eta_sec = (remaining / rate) if rate > 0 else None
    else:
        eta_sec = None
    return progress_pct, eta_sec


def _run_group(run_id: str) -> str:
    if "/" in run_id:
        return run_id.split("/", 1)[0]
    return "default"


def _read_exposure_with_mtime(exposure_path: Path, runs_dir: Path) -> tuple[Any, float | None]:
    """Read exposure.json and its mtime safely if it exists within runs_dir."""
    if not _is_within(exposure_path, runs_dir):
        return None, None
    try:
        if not exposure_path.is_file():
            return None, None
        exp_mtime = exposure_path.stat().st_mtime
    except OSError:
        return None, None
    return read_json_safe(exposure_path), exp_mtime


def summarize_run(
    run_id: str,
    parsed: dict[str, Any],
    exposure: dict[str, Any] | None,
    now: float | None = None,
    exposure_mtime: float | None = None,
) -> dict[str, Any]:
    """Build overview summary dictionary for a single run."""
    now = time.time() if now is None else now
    header = parsed["header"] or {}
    train_steps = parsed["train_steps"]
    val_evals = parsed["val_evals"]
    summary = parsed["summary"]
    mtime = parsed["mtime"]

    status = _compute_run_status(summary, mtime, now)
    latest_step = train_steps[-1] if train_steps else {}
    latest_val = val_evals[-1] if val_evals else {}

    train_config = header.get("train_config")
    if not isinstance(train_config, dict):
        train_config = {}

    step = (
        summary.get("step")
        if (summary is not None and summary.get("step") is not None)
        else latest_step.get("step")
    )
    tokens_seen = (
        summary.get("tokens_seen")
        if (summary is not None and summary.get("tokens_seen") is not None)
        else latest_step.get("tokens_seen")
    )
    masked_tokens_seen = (
        summary.get("masked_tokens_seen")
        if (summary is not None and summary.get("masked_tokens_seen") is not None)
        else latest_step.get("masked_tokens_seen")
    )
    flops_cumulative = (
        summary.get("flops_cumulative")
        if (summary is not None and summary.get("flops_cumulative") is not None)
        else latest_step.get("flops_cumulative")
    )
    wall_clock_sec = (
        summary.get("wall_clock_sec")
        if (summary is not None and summary.get("wall_clock_sec") is not None)
        else latest_step.get("wall_clock_sec")
    )

    best_val_loss = _compute_best_val_loss(val_evals, summary)
    progress_pct, eta_sec = _compute_progress_and_eta(
        status=status,
        target_flops=_finite_number(train_config.get("target_flops")),
        flops_cumulative=_finite_number(flops_cumulative),
        wall_clock_sec=_finite_number(wall_clock_sec),
    )

    return {
        "run_id": run_id,
        "group": _run_group(run_id),
        "status": status,
        "progress_pct": progress_pct,
        "eta_sec": eta_sec,
        "arch": header.get("arch"),
        "n_total_params": header.get("n_total_params"),
        "n_non_emb_params": header.get("n_non_emb_params"),
        "train_config": train_config,
        "platform": header.get("platform"),
        "torch_version": header.get("torch_version"),
        "cuda_device": header.get("cuda_device"),
        "step": step,
        "tokens_seen": tokens_seen,
        "masked_tokens_seen": masked_tokens_seen,
        "flops_cumulative": flops_cumulative,
        "wall_clock_sec": wall_clock_sec,
        "train_loss": latest_step.get("train_loss"),
        "grad_norm": latest_step.get("grad_norm"),
        "lr": latest_step.get("lr") if latest_step.get("lr") is not None else train_config.get("lr"),
        "peak_mem_mb": latest_step.get("peak_mem_mb"),
        "tokens_per_sec": latest_step.get("tokens_per_sec"),
        "padding_fraction": latest_step.get("padding_fraction"),
        "current_partition_id": latest_step.get("current_partition_id"),
        "partition_seq_cursor": latest_step.get("partition_seq_cursor"),
        "best_val_loss": best_val_loss,
        "latest_val_loss": latest_val.get("val_loss"),
        "latest_val_ppl": latest_val.get("val_ppl"),
        "num_train_steps": len(train_steps),
        "num_val_evals": len(val_evals),
        "malformed_lines": parsed["malformed_lines"],
        "mtime": mtime,
        "size_bytes": parsed["size_bytes"],
        "exposure_mtime": exposure_mtime,
        "exposure": exposure,
    }


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def discover_telemetry_files(runs_dir: Path, max_depth: int = MAX_DISCOVERY_DEPTH) -> list[tuple[str, Path]]:
    """Recursively discover telemetry.jsonl files under runs_dir up to max_depth."""
    if not runs_dir.exists() or not runs_dir.is_dir():
        return []

    base = runs_dir.resolve()
    found: list[tuple[str, Path]] = []

    for root, dirs, files in os.walk(base, followlinks=False):
        root_path = Path(root)
        try:
            rel = root_path.relative_to(base)
        except ValueError:
            dirs[:] = []
            continue

        depth = len(rel.parts)
        if "telemetry.jsonl" in files:
            telemetry_path = root_path / "telemetry.jsonl"
            if telemetry_path.is_file() and _is_within(telemetry_path, base):
                run_id = rel.as_posix() if depth > 0 else "."
                found.append((run_id, telemetry_path))

        if depth >= max_depth:
            dirs[:] = []
        else:
            dirs[:] = sorted(d for d in dirs if not d.startswith("."))

    found.sort(key=lambda item: item[0])
    return found


def build_overview(
    runs_dir: Path,
    partitions_dir: Path | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    """Build the full /api/overview JSON payload."""
    now = time.time() if now is None else now
    runs: list[dict[str, Any]] = []

    for run_id, telemetry_path in discover_telemetry_files(runs_dir):
        try:
            parsed = parse_telemetry_jsonl(telemetry_path)
        except OSError:
            continue
        exposure_path = telemetry_path.parent / "exposure.json"
        exposure, exposure_mtime = _read_exposure_with_mtime(exposure_path, runs_dir)
        runs.append(summarize_run(run_id, parsed, exposure, now=now, exposure_mtime=exposure_mtime))

    partitions = None
    if partitions_dir is not None:
        partitions = read_json_safe(partitions_dir / "build_summary.json")

    return {
        "generated_at": datetime.datetime.fromtimestamp(now, tz=datetime.timezone.utc).isoformat(),
        "runs": runs,
        "partitions": partitions,
    }


class PathTraversalError(ValueError):
    """Raised when a requested run_id attempts to escape runs_dir."""


def resolve_run_dir(runs_dir: Path, run_id: str) -> Path:
    """Safely resolve a run_id inside runs_dir, rejecting any traversal attempts."""
    if not run_id or "\x00" in run_id or "\\" in run_id:
        raise PathTraversalError("Invalid run id")

    if run_id.startswith("/") or os.path.isabs(run_id):
        raise PathTraversalError("Absolute paths are not allowed")

    rel_path = Path(run_id)
    if ".." in rel_path.parts:
        raise PathTraversalError("Parent directory traversal is not allowed")

    base = runs_dir.resolve()
    candidate = (base / rel_path).resolve()

    if not _is_within(candidate, base):
        raise PathTraversalError("Resolved path escapes runs directory")

    return candidate


def load_run_detail(
    runs_dir: Path,
    run_id: str,
    now: float | None = None,
) -> dict[str, Any] | None:
    """Load full telemetry & exposure for a single run_id. Returns None if not found."""
    now = time.time() if now is None else now
    run_dir = resolve_run_dir(runs_dir, run_id)
    telemetry_path = (run_dir / "telemetry.jsonl").resolve()

    if not _is_within(telemetry_path, runs_dir):
        raise PathTraversalError("Telemetry path escapes runs directory")

    if not telemetry_path.is_file():
        return None

    parsed = parse_telemetry_jsonl(telemetry_path)
    exposure_path = (run_dir / "exposure.json").resolve()
    exposure, exposure_mtime = _read_exposure_with_mtime(exposure_path, runs_dir)
    overview_summary = summarize_run(run_id, parsed, exposure, now=now, exposure_mtime=exposure_mtime)

    return {
        "run_id": run_id,
        "group": overview_summary["group"],
        "status": overview_summary["status"],
        "progress_pct": overview_summary["progress_pct"],
        "eta_sec": overview_summary["eta_sec"],
        "best_val_loss": overview_summary["best_val_loss"],
        "header": parsed["header"],
        "train_steps": parsed["train_steps"],
        "val_evals": parsed["val_evals"],
        "summary": parsed["summary"],
        "exposure": exposure,
        "malformed_lines": parsed["malformed_lines"],
        "mtime": parsed["mtime"],
        "size_bytes": parsed["size_bytes"],
        "exposure_mtime": exposure_mtime,
    }


class DashboardServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        runs_dir: Path,
        partitions_dir: Path | None = None,
        index_html_path: Path | None = None,
        quiet: bool = False,
    ) -> None:
        self.runs_dir = Path(runs_dir)
        self.partitions_dir = Path(partitions_dir) if partitions_dir is not None else None
        self.index_html_path = (
            Path(index_html_path)
            if index_html_path is not None
            else Path(__file__).resolve().parent / "index.html"
        )
        self.quiet = quiet
        super().__init__(server_address, DashboardRequestHandler)


class DashboardRequestHandler(BaseHTTPRequestHandler):
    server: DashboardServer

    def log_message(self, format: str, *args: Any) -> None:
        if not self.server.quiet:
            super().log_message(format, *args)

    def _send_bytes(
        self,
        status: int,
        body: bytes,
        content_type: str,
        cache_control: str = "no-store",
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache_control)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, payload: Any) -> None:
        body = safe_json_dumps(payload)
        self._send_bytes(status, body, "application/json; charset=utf-8", "no-store")

    def do_GET(self) -> None:
        parsed_url = urlparse(self.path)
        path = parsed_url.path

        if path in ("/", "/index.html"):
            try:
                html_bytes = self.server.index_html_path.read_bytes()
            except OSError:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "index.html not found"})
                return
            self._send_bytes(HTTPStatus.OK, html_bytes, "text/html; charset=utf-8", "no-cache")
            return

        if path == "/api/overview":
            payload = build_overview(self.server.runs_dir, self.server.partitions_dir)
            self._send_json(HTTPStatus.OK, payload)
            return

        if path == "/api/run":
            qs = parse_qs(parsed_url.query, keep_blank_values=False)
            ids = qs.get("id")
            if not ids or not ids[0]:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Missing required query parameter: id"})
                return
            run_id = ids[0]
            try:
                detail = load_run_detail(self.server.runs_dir, run_id)
            except PathTraversalError as exc:
                self._send_json(HTTPStatus.FORBIDDEN, {"error": str(exc)})
                return
            except OSError:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Failed to read run telemetry"})
                return

            if detail is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Run not found: {run_id}"})
                return

            self._send_json(HTTPStatus.OK, detail)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})


def create_server(
    runs_dir: str | Path,
    partitions_dir: str | Path | None = None,
    host: str = "0.0.0.0",
    port: int = 8740,
    quiet: bool = False,
) -> DashboardServer:
    return DashboardServer(
        server_address=(host, port),
        runs_dir=Path(runs_dir),
        partitions_dir=Path(partitions_dir) if partitions_dir is not None else None,
        quiet=quiet,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Zero-dependency live web monitoring dashboard for scaling-study ML training runs."
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=Path("./runs"),
        help="Root directory containing training run subdirectories (default: ./runs)",
    )
    parser.add_argument(
        "--partitions-dir",
        type=Path,
        default=None,
        help="Optional directory containing build_summary.json",
    )
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Bind host address (default: 0.0.0.0)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8740,
        help="Bind port (default: 8740)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    server = create_server(
        runs_dir=args.runs_dir,
        partitions_dir=args.partitions_dir,
        host=args.host,
        port=args.port,
    )
    addr, port = server.server_address
    print(f"Scaling Study Dashboard listening on http://{addr}:{port}")
    print(f"  runs_dir:       {args.runs_dir.resolve()}")
    if args.partitions_dir is not None:
        print(f"  partitions_dir: {args.partitions_dir.resolve()}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
