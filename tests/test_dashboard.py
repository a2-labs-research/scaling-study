#!/usr/bin/env python3
"""Unit and live HTTP integration tests for the scaling-study monitoring dashboard."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

# Ensure sibling server.py is importable regardless of cwd
DASHBOARD_DIR = Path(__file__).resolve().parent
if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

import server  # noqa: E402


def _write_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _sample_run_start(arch: str = "ESM2Model", lr: float = 3e-4, target_flops: float = 1e16) -> str:
    return json.dumps({
        "event": "run_start",
        "arch": arch,
        "n_total_params": 10_000_000,
        "n_non_emb_params": 8_500_000,
        "train_config": {
            "target_flops": target_flops,
            "global_batch_tokens": 65536,
            "lr": lr,
            "weight_decay": 0.1,
            "precision": "bf16",
            "device": "cuda",
            "seed": 42,
        },
        "platform": "Linux-x86_64",
        "torch_version": "2.4.0",
        "cuda_device": "NVIDIA H100",
    })


def _sample_train_step(
    step: int,
    flops: int = 2_500_000_000_000_000,
    train_loss: float = 2.45,
    wall_clock_sec: float = 100.0,
) -> str:
    return json.dumps({
        "event": "train_step",
        "step": step,
        "tokens_seen": step * 65536,
        "masked_tokens_seen": step * 9830,
        "flops_cumulative": flops,
        "wall_clock_sec": wall_clock_sec,
        "train_loss": train_loss,
        "grad_norm": 0.85,
        "lr": 3e-4,
        "peak_mem_mb": 14320.5,
        "tokens_per_sec": 125000.0,
        "padding_fraction": 0.04,
        "current_partition_id": "part_0001",
        "partition_seq_cursor": step * 128,
    })


def _sample_val_eval(step: int, flops: int, val_loss: float) -> str:
    return json.dumps({
        "event": "val_eval",
        "step": step,
        "flops_cumulative": flops,
        "tokens_seen": step * 65536,
        "val_loss": val_loss,
        "val_ppl": 10.5,
        "val_masked_tokens": 50000,
    })


def _sample_run_end(step: int, flops: int, best_val_loss: float | None = 2.15) -> str:
    return json.dumps({
        "event": "run_end",
        "step": step,
        "tokens_seen": step * 65536,
        "masked_tokens_seen": step * 9830,
        "flops_cumulative": flops,
        "wall_clock_sec": 400.0,
        "best_val_loss": best_val_loss,
        "exposure_sha256": "abc123def456",
    })


class TestParserAndDiscovery(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.runs_dir = self.root / "runs"
        self.runs_dir.mkdir()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_empty_and_nonexistent_dirs(self) -> None:
        overview = server.build_overview(self.runs_dir, partitions_dir=None)
        self.assertEqual(overview["runs"], [])
        self.assertIsNone(overview["partitions"])
        self.assertIn("generated_at", overview)

        missing_dir = self.root / "does_not_exist"
        overview2 = server.build_overview(missing_dir, partitions_dir=missing_dir)
        self.assertEqual(overview2["runs"], [])
        self.assertIsNone(overview2["partitions"])

    def test_partial_and_malformed_trailing_jsonl(self) -> None:
        tel = self.runs_dir / "live_run" / "telemetry.jsonl"
        _write_lines(tel, [
            _sample_run_start("ESM2Model"),
            _sample_train_step(1, flops=1_000_000_000_000_000, train_loss=2.9),
            "42",  # non-dict JSON
            '{"event": "train_step", "step": 2, "train_lo',  # truncated trailing line
        ])
        parsed = server.parse_telemetry_jsonl(tel)
        self.assertIsNotNone(parsed["header"])
        self.assertEqual(len(parsed["train_steps"]), 1)
        self.assertEqual(parsed["train_steps"][0]["step"], 1)
        self.assertEqual(parsed["malformed_lines"], 2)

    def test_nan_and_inf_sanitization(self) -> None:
        tel = self.runs_dir / "nan_run" / "telemetry.jsonl"
        _write_lines(tel, [
            _sample_run_start("BiMamba1Model"),
            '{"event": "train_step", "step": 1, "flops_cumulative": 1000, "wall_clock_sec": 10.0, "train_loss": NaN, "grad_norm": Infinity, "lr": -Infinity}',
            '{"event": "val_eval", "step": 1, "flops_cumulative": 1000, "tokens_seen": 100, "val_loss": NaN, "val_ppl": Infinity, "val_masked_tokens": 10}',
            '{"event": "val_eval", "step": 2, "flops_cumulative": 2000, "tokens_seen": 200, "val_loss": 2.34, "val_ppl": 10.38, "val_masked_tokens": 10}',
        ])
        parsed = server.parse_telemetry_jsonl(tel)
        step1 = parsed["train_steps"][0]
        self.assertIsNone(step1["train_loss"])
        self.assertIsNone(step1["grad_norm"])
        self.assertIsNone(step1["lr"])
        self.assertIsNone(parsed["val_evals"][0]["val_loss"])
        self.assertIsNone(parsed["val_evals"][0]["val_ppl"])

        summary = server.summarize_run("nan_run", parsed, exposure=None)
        self.assertAlmostEqual(summary["best_val_loss"], 2.34)

        raw_bytes = server.safe_json_dumps(summary)
        self.assertNotIn(b"NaN", raw_bytes)
        self.assertNotIn(b"Infinity", raw_bytes)
        # Ensure strict JSON decoding works
        decoded = json.loads(raw_bytes.decode("utf-8"))
        self.assertIsNone(decoded["train_loss"])

    def test_nested_discovery_and_depth_limit(self) -> None:
        _write_lines(self.runs_dir / "run_d1" / "telemetry.jsonl", [_sample_run_start()])
        _write_lines(self.runs_dir / "c1" / "esm2_lr3e-4" / "telemetry.jsonl", [_sample_run_start()])
        _write_lines(self.runs_dir / "a" / "b" / "c" / "d4" / "telemetry.jsonl", [_sample_run_start()])
        _write_lines(self.runs_dir / "a" / "b" / "c" / "d4" / "too_deep_d5" / "telemetry.jsonl", [_sample_run_start()])

        found = server.discover_telemetry_files(self.runs_dir, max_depth=4)
        ids = [run_id for run_id, _ in found]
        self.assertEqual(ids, ["a/b/c/d4", "c1/esm2_lr3e-4", "run_d1"])

        overview = server.build_overview(self.runs_dir)
        by_id = {r["run_id"]: r for r in overview["runs"]}
        self.assertEqual(by_id["run_d1"]["group"], "default")
        self.assertEqual(by_id["c1/esm2_lr3e-4"]["group"], "c1")
        self.assertIsNone(by_id["run_d1"]["exposure"])

    def test_status_running_stalled_completed_and_eta(self) -> None:
        now = 1_700_000_000.0

        running_tel = self.runs_dir / "r_running" / "telemetry.jsonl"
        _write_lines(running_tel, [
            _sample_run_start(target_flops=1e16),
            _sample_train_step(10, flops=2_500_000_000_000_000, wall_clock_sec=100.0),
        ])
        os.utime(running_tel, (now - 10, now - 10))

        stalled_tel = self.runs_dir / "r_stalled" / "telemetry.jsonl"
        _write_lines(stalled_tel, [
            _sample_run_start(target_flops=1e16),
            _sample_train_step(5, flops=1_000_000_000_000_000, wall_clock_sec=50.0),
        ])
        os.utime(stalled_tel, (now - 600, now - 600))

        done_tel = self.runs_dir / "r_done" / "telemetry.jsonl"
        _write_lines(done_tel, [
            _sample_run_start(target_flops=1e16),
            _sample_train_step(40, flops=10_000_000_000_000_000, wall_clock_sec=400.0),
            _sample_val_eval(40, flops=10_000_000_000_000_000, val_loss=2.12),
            _sample_run_end(40, flops=10_000_000_000_000_000, best_val_loss=2.12),
        ])
        os.utime(done_tel, (now - 1000, now - 1000))

        overview = server.build_overview(self.runs_dir, now=now)
        by_id = {r["run_id"]: r for r in overview["runs"]}

        self.assertEqual(by_id["r_running"]["status"], "running")
        self.assertAlmostEqual(by_id["r_running"]["progress_pct"], 25.0)
        self.assertAlmostEqual(by_id["r_running"]["eta_sec"], 300.0)

        self.assertEqual(by_id["r_stalled"]["status"], "stalled")
        self.assertAlmostEqual(by_id["r_stalled"]["progress_pct"], 10.0)

        self.assertEqual(by_id["r_done"]["status"], "completed")
        self.assertAlmostEqual(by_id["r_done"]["progress_pct"], 100.0)
        self.assertAlmostEqual(by_id["r_done"]["eta_sec"], 0.0)
        self.assertAlmostEqual(by_id["r_done"]["best_val_loss"], 2.12)

    def test_path_traversal_blocking(self) -> None:
        outside_dir = self.root / "secret_outside"
        _write_lines(outside_dir / "telemetry.jsonl", [_sample_run_start()])

        bad_ids = [
            "",
            "../secret_outside",
            "c1/../../secret_outside",
            "/etc/passwd",
            str(outside_dir),
            "foo\\bar",
            "run\x00evil",
        ]
        for bad in bad_ids:
            with self.assertRaises(server.PathTraversalError, msg=f"Failed to reject {bad!r}"):
                server.resolve_run_dir(self.runs_dir, bad)

        # Symlink escaping runs_dir must also be rejected
        escape_link = self.runs_dir / "escape_link"
        escape_link.symlink_to(outside_dir)
        with self.assertRaises(server.PathTraversalError):
            server.resolve_run_dir(self.runs_dir, "escape_link")


class TestLiveHTTPServer(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.runs_dir = self.root / "runs"
        self.parts_dir = self.root / "partitions"
        self.runs_dir.mkdir()
        self.parts_dir.mkdir()

        # Populate a C1 sweep run + exposure.json
        run_dir = self.runs_dir / "c1" / "esm2_lr3e-4"
        _write_lines(run_dir / "telemetry.jsonl", [
            _sample_run_start("ESM2Model", lr=3e-4, target_flops=1e16),
            _sample_train_step(1, flops=2_000_000_000_000_000, train_loss=2.8, wall_clock_sec=50.0),
            _sample_val_eval(1, flops=2_000_000_000_000_000, val_loss=2.65),
        ])
        (run_dir / "exposure.json").write_text(
            json.dumps({
                "corpus": "uniref50",
                "partitions_full": ["p000", "p001"],
                "partition_partial": {"id": "p002", "seq_cursor": 512},
                "total_sequences_seen": 10512,
                "total_tokens_seen": 655360,
                "exposure_sha256": "deadbeef1234",
            }),
            encoding="utf-8",
        )

        # Populate build_summary.json
        (self.parts_dir / "build_summary.json").write_text(
            json.dumps({
                "val_blocklist_sha256": "blocklist_sha_999",
                "val_blocklist_sequences": 50000,
                "corpora": {
                    "uniref50": {
                        "sets": {
                            "1M": {"num_partitions": 4, "total_sequences": 1_000_000, "total_tokens": 300_000_000},
                            "100M": {"num_partitions": 40, "total_sequences": 100_000_000, "total_tokens": 30_000_000_000},
                        }
                    }
                },
            }),
            encoding="utf-8",
        )

        self.srv = server.create_server(
            runs_dir=self.runs_dir,
            partitions_dir=self.parts_dir,
            host="127.0.0.1",
            port=0,
            quiet=True,
        )
        self.port = self.srv.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()
        self.thread.join(timeout=2)
        self._tmp.cleanup()

    def _get(self, path: str) -> tuple[int, str, bytes]:
        url = self.base_url + path
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                return resp.status, resp.headers.get("Content-Type", ""), resp.read()
        except urllib.error.HTTPError as err:
            return err.code, err.headers.get("Content-Type", ""), err.read()

    def test_index_html_served_offline_safe(self) -> None:
        status, ctype, body = self._get("/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", ctype)
        html = body.decode("utf-8")
        self.assertIn("scaling-study", html)
        # Ensure zero external CDN dependencies (only W3C SVG XML namespace allowed)
        html_no_svg_ns = html.replace("http://www.w3.org/2000/svg", "")
        self.assertNotIn("https://", html_no_svg_ns)
        self.assertNotIn("http://", html_no_svg_ns)
        # Regression checks for reviewer findings
        self.assertNotIn('preserveAspectRatio', html)
        self.assertIn("ResizeObserver", html)
        self.assertIn("refreshInFlight", html)
        self.assertIn("detailCacheKey", html)
        self.assertIn("Array.isArray(exp)", html)

    def test_api_overview_and_live_growth(self) -> None:
        status, ctype, body = self._get("/api/overview")
        self.assertEqual(status, 200)
        self.assertIn("application/json", ctype)
        data = json.loads(body.decode("utf-8"))
        self.assertEqual(len(data["runs"]), 1)
        run = data["runs"][0]
        self.assertEqual(run["run_id"], "c1/esm2_lr3e-4")
        self.assertEqual(run["group"], "c1")
        self.assertEqual(run["status"], "running")
        self.assertEqual(run["arch"], "ESM2Model")
        self.assertEqual(run["exposure"]["corpus"], "uniref50")
        self.assertEqual(data["partitions"]["val_blocklist_sequences"], 50000)

        # Simulate live training appending another step + run_end
        tel_path = self.runs_dir / "c1" / "esm2_lr3e-4" / "telemetry.jsonl"
        with tel_path.open("a", encoding="utf-8") as f:
            f.write(_sample_train_step(2, flops=10_000_000_000_000_000, train_loss=2.2) + "\n")
            f.write(_sample_run_end(2, flops=10_000_000_000_000_000, best_val_loss=2.15) + "\n")

        status2, _, body2 = self._get("/api/overview")
        self.assertEqual(status2, 200)
        run2 = json.loads(body2.decode("utf-8"))["runs"][0]
        self.assertEqual(run2["status"], "completed")
        self.assertEqual(run2["step"], 2)
        self.assertAlmostEqual(run2["best_val_loss"], 2.15)

    def test_api_run_detail_and_error_codes(self) -> None:
        q = urllib.parse.urlencode({"id": "c1/esm2_lr3e-4"})
        status, _, body = self._get(f"/api/run?{q}")
        self.assertEqual(status, 200)
        detail = json.loads(body.decode("utf-8"))
        self.assertEqual(detail["run_id"], "c1/esm2_lr3e-4")
        self.assertEqual(detail["header"]["arch"], "ESM2Model")
        self.assertEqual(len(detail["train_steps"]), 1)
        self.assertEqual(len(detail["val_evals"]), 1)
        self.assertIsNone(detail["summary"])
        self.assertEqual(detail["exposure"]["exposure_sha256"], "deadbeef1234")

        # Missing id -> 400
        status_400, _, _ = self._get("/api/run")
        self.assertEqual(status_400, 400)

        # Path traversal -> 403
        q_trav = urllib.parse.urlencode({"id": "../partitions"})
        status_403, _, _ = self._get(f"/api/run?{q_trav}")
        self.assertEqual(status_403, 403)

        # Non-existent run -> 404
        q_missing = urllib.parse.urlencode({"id": "c1/nonexistent"})
        status_404, _, _ = self._get(f"/api/run?{q_missing}")
        self.assertEqual(status_404, 404)

        # Unknown route -> 404
        status_route, _, _ = self._get("/api/unknown")
        self.assertEqual(status_route, 404)

    def test_cache_key_metadata_size_bytes_and_exposure_mtime(self) -> None:
        status, _, body = self._get("/api/overview")
        self.assertEqual(status, 200)
        run1 = json.loads(body.decode("utf-8"))["runs"][0]
        self.assertIsInstance(run1["size_bytes"], int)
        self.assertGreater(run1["size_bytes"], 0)
        self.assertIsInstance(run1["exposure_mtime"], float)

        q = urllib.parse.urlencode({"id": "c1/esm2_lr3e-4"})
        status_d, _, body_d = self._get(f"/api/run?{q}")
        self.assertEqual(status_d, 200)
        detail1 = json.loads(body_d.decode("utf-8"))
        self.assertEqual(detail1["size_bytes"], run1["size_bytes"])
        self.assertEqual(detail1["exposure_mtime"], run1["exposure_mtime"])

        # Append to telemetry.jsonl while preserving mtime -> size_bytes must still change
        tel_path = self.runs_dir / "c1" / "esm2_lr3e-4" / "telemetry.jsonl"
        orig_mtime = tel_path.stat().st_mtime
        with tel_path.open("a", encoding="utf-8") as f:
            f.write(_sample_train_step(2, flops=4_000_000_000_000_000, train_loss=2.5) + "\n")
        os.utime(tel_path, (orig_mtime, orig_mtime))

        # Update exposure.json mtime -> exposure_mtime must change
        exp_path = self.runs_dir / "c1" / "esm2_lr3e-4" / "exposure.json"
        new_exp_mtime = run1["exposure_mtime"] + 10.0
        os.utime(exp_path, (new_exp_mtime, new_exp_mtime))

        _, _, body2 = self._get("/api/overview")
        run2 = json.loads(body2.decode("utf-8"))["runs"][0]
        self.assertEqual(run2["mtime"], run1["mtime"])
        self.assertGreater(run2["size_bytes"], run1["size_bytes"])
        self.assertGreater(run2["exposure_mtime"], run1["exposure_mtime"])

    def test_generic_500_without_path_leak(self) -> None:
        from unittest import mock

        q = urllib.parse.urlencode({"id": "c1/esm2_lr3e-4"})
        with mock.patch.object(
            server,
            "load_run_detail",
            side_effect=OSError("/secret/internal/path permission denied"),
        ):
            status, _, body = self._get(f"/api/run?{q}")
        self.assertEqual(status, 500)
        payload = json.loads(body.decode("utf-8"))
        self.assertEqual(payload["error"], "Failed to read run telemetry")
        self.assertNotIn("/secret/internal/path", body.decode("utf-8"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
