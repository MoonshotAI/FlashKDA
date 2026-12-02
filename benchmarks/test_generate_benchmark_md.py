import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import generate_benchmark_md as report


def case(h, *, varlen=False, include_gdn=True):
    header = (
        f"varlen shape=[8192,{h},128] seq_lens=[4096, 4096]"
        if varlen else f"shape=[8192,{h},128]"
    )
    rows = [
        header + " warmup=30 iters=200 repeats=5",
        "  flash_kda (fp32 state): mean=1.0000 ms, min=1.0000 ms, max=1.0000 ms",
        "  chunk_kda: mean=2.0000 ms, min=2.0000 ms, max=2.0000 ms",
    ]
    if include_gdn:
        rows.append(
            "  chunk_gated_delta_rule: mean=3.0000 ms, min=3.0000 ms, max=3.0000 ms"
        )
    return "\n".join(rows) + "\n"


class BenchmarkReportTest(unittest.TestCase):
    def run_report(self, path, first, second):
        stderr = io.StringIO()
        status = 0
        with (
            patch.object(report, "run_bench", side_effect=[first, second]),
            patch.object(report.sys, "argv", ["generate_benchmark_md.py", "-o", str(path)]),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(stderr),
        ):
            try:
                report.main()
            except SystemExit as exc:
                status = exc.code
        return status, stderr.getvalue()

    def test_rejects_partially_parsed_run_without_overwriting_report(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "bench.md"
            output.write_text("existing report", encoding="utf-8")
            status, diagnostic = self.run_report(
                output,
                case(96) + case(96, varlen=True, include_gdn=False),
                case(64) + case(64, varlen=True),
            )
            self.assertNotEqual(status, 0)
            self.assertIn("first run", diagnostic)
            self.assertIn("case 2", diagnostic)
            self.assertIn("chunk_gated_delta_rule", diagnostic)
            self.assertEqual(output.read_text(encoding="utf-8"), "existing report")

    def test_rejects_empty_run_without_creating_report(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "bench.md"
            status, diagnostic = self.run_report(output, case(96), "seed=42\n")
            self.assertNotEqual(status, 0)
            self.assertIn("H=64 run", diagnostic)
            self.assertFalse(output.exists())

    def test_writes_complete_report(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "bench.md"
            status, diagnostic = self.run_report(
                output,
                case(96) + case(96, varlen=True),
                case(64) + case(64, varlen=True),
            )
            self.assertEqual((status, diagnostic), (0, ""))
            markdown = output.read_text(encoding="utf-8")
            self.assertIn("H=96", markdown)
            self.assertIn("H=64", markdown)
            self.assertEqual(markdown.count("| Varlen,"), 2)
            self.assertEqual(markdown.count("| Fixed |"), 2)


if __name__ == "__main__":
    unittest.main()
