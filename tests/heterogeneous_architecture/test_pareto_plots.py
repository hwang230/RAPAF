#!/usr/bin/env python3
"""Unit tests for RAPAF Pareto-front and Suite A/B/C bar-chart generators."""

import json
import pathlib
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "experiments"))

import excalidraw_graphs as eg
import experiments as exp


def _boxes_overlap(a, b):
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


class ParetoPlotTests(unittest.TestCase):
    def test_tight_ticks_non_negative_and_tight(self):
        lo, hi, ticks = eg.tight_ticks(150.0, 492.0, count=6, non_negative=True)
        self.assertGreaterEqual(lo, 100.0)
        self.assertLessEqual(hi, 550.0)
        self.assertGreaterEqual(len(ticks), 3)
        self.assertTrue(all(lo <= t <= hi for t in ticks))

        lo_z, hi_z, ticks_z = eg.tight_ticks(0.0, 22451.0, count=6, non_negative=True)
        self.assertEqual(lo_z, 0.0)
        self.assertTrue(all(t >= 0.0 for t in ticks_z))

    def test_log_ticks_positive_and_zero_symlog(self):
        t_lo, t_hi, fn, ticks, mode = eg.log_ticks([41.0, 239.0, 5306.0, 22451.0], 680.0)
        self.assertEqual(mode, "log")
        self.assertLess(t_lo, fn(41.0))
        self.assertGreater(t_hi, fn(22451.0))
        self.assertGreaterEqual(len(ticks), 3)
        self.assertTrue(all(t > 0 for t in ticks))

        t_lo_s, t_hi_s, fn_s, ticks_s, mode_s = eg.log_ticks([0.0, 48.0, 12000.0], 680.0)
        self.assertEqual(mode_s, "symlog")
        self.assertIn(0.0, ticks_s)
        self.assertLess(t_lo_s, fn_s(0.0))
        self.assertGreater(t_hi_s, fn_s(12000.0))

    def test_pareto_card_visual_hierarchy_and_zero_label_overlaps(self):
        # Dense clustered frontier (simulating Convolution/DDR4 DSP p95) + distant dominated points
        points = [
            {"x": 155.0, "y": 3.92, "label": "32G 2/4", "series": "32GiB/s", "custom_data": {"cid": "f1"}},
            {"x": 155.0, "y": 3.92, "label": "32G 4/4", "series": "32GiB/s", "custom_data": {"cid": "f1-tie"}},
            {"x": 160.0, "y": 3.925, "label": "32G 8/4", "series": "32GiB/s", "custom_data": {"cid": "f2"}},
            {"x": 166.0, "y": 3.928, "label": "32G 8/2", "series": "32GiB/s", "custom_data": {"cid": "f3"}},
            {"x": 173.0, "y": 3.932, "label": "32G 16/4", "series": "32GiB/s", "custom_data": {"cid": "f4"}},
        ] + [
            {"x": 200.0 + i * 18.0, "y": 2.8 + (i % 5) * 0.18, "label": f"dom-{i}", "series": "8GiB/s"}
            for i in range(20)
        ]
        board = eg.ExcalidrawBoard(1680, "Test Pareto", "Subtitle", margin=42.0)
        board.add_pareto_card(
            "p1", 42.0, 140.0, 783.0, 520.0,
            title="Clustered frontier",
            points=points,
            x_label="DSP p95 (ns)",
            y_label="Throughput (GB/s)",
            reference={"x": 145.0, "y": 3.945, "label": "xbar ref"},
            series_colors={"8GiB/s": "#d35400", "32GiB/s": "#7c3aed"},
        )
        doc, _, _ = board.finish()
        self.assertEqual(doc["type"], "excalidraw")
        self.assertEqual(doc["version"], 2)

        elems = {e["id"]: e for e in doc["elements"]}
        self.assertIn("p1-dom-zone", elems)
        self.assertIn("p1-dom-step", elems)
        self.assertIn("p1-front-glow", elems)
        self.assertIn("p1-front-line", elems)

        # Visual hierarchy: frontier outer ring >= 2.5x dominated dot diameter; dominated opacity <= 40
        dom_dots = [e for eid, e in elems.items() if eid.startswith("p1-dom-") and e["type"] == "ellipse"]
        fr_rings = [e for eid, e in elems.items() if eid.startswith("p1-frring-")]
        fr_cores = [e for eid, e in elems.items() if eid.startswith("p1-fr-")]
        self.assertEqual(len(dom_dots), 20)
        self.assertEqual(len(fr_rings), 4)  # 5 frontier configs deduplicated into 4 unique coordinates
        self.assertGreaterEqual(fr_rings[0]["width"], dom_dots[0]["width"] * 2.5)
        self.assertLessEqual(dom_dots[0]["opacity"], 40)

        # Tied provenance preserved in customData
        tied_elem = next(e for e in fr_cores if (e.get("customData") or {}).get("tiedCount") == 2)
        self.assertEqual(len(tied_elem["customData"]["tiedConfigurations"]), 2)

        # Zero pairwise overlaps among all callout pills, xbar ref pill, and direction badge
        pill_ids = [
            eid for eid in elems
            if eid.startswith("p1-tagbg-") or eid in ("p1-refbg", "p1-badge-bg")
        ]
        self.assertGreaterEqual(len(pill_ids), 5)
        boxes = [
            (eid, (elems[eid]["x"], elems[eid]["y"], elems[eid]["x"] + elems[eid]["width"], elems[eid]["y"] + elems[eid]["height"]))
            for eid in pill_ids
        ]
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                self.assertFalse(
                    _boxes_overlap(boxes[i][1], boxes[j][1]),
                    f"Callout boxes {boxes[i][0]} and {boxes[j][0]} overlap: {boxes[i][1]} vs {boxes[j][1]}",
                )

    def test_single_point_frontier_and_log_scale(self):
        points = [
            {"x": 48.0, "y": 7.54, "label": "32G 16/4", "series": "32GiB/s"},
            {"x": 48.0, "y": 7.54, "label": "32G 16/8", "series": "32GiB/s"},
            {"x": 4500.0, "y": 6.1, "label": "16G 4/4", "series": "16GiB/s"},
            {"x": 28000.0, "y": 4.2, "label": "4G 2/2", "series": "4GiB/s"},
        ]
        board = eg.ExcalidrawBoard(1680, "Log Pareto", "Single optimum", margin=42.0)
        board.add_pareto_card(
            "plog", 42.0, 140.0, 783.0, 520.0,
            title="No-credit congestion",
            points=points,
            x_label="Queue stalls",
            y_label="Throughput (GB/s)",
            x_scale="log",
            series_colors={"4GiB/s": "#1769aa", "16GiB/s": "#27823b", "32GiB/s": "#7c3aed"},
        )
        doc, _, _ = board.finish()
        elems = {e["id"]: e for e in doc["elements"]}
        self.assertIn("plog-dom-zone", elems)
        self.assertIn("plog-dom-step", elems)
        self.assertIn("log scale", elems["plog-xlbl"]["text"].lower())

    def test_sample_spec_generation(self):
        sample = REPO_ROOT / ".agents" / "skills" / "excalidraw-graphs" / "examples" / "sample_spec.json"
        try:
            eg._load_pyplot()
            has_mpl = True
        except Exception:
            has_mpl = False
        with tempfile.TemporaryDirectory() as tmp:
            exc_path, png_path = eg.generate_from_spec(sample, pathlib.Path(tmp) / "sample", render_png=has_mpl)
            data = json.loads(exc_path.read_text(encoding="utf-8"))
            self.assertEqual(data["type"], "excalidraw")
            self.assertEqual(data["version"], 2)
            if has_mpl:
                self.assertTrue(png_path.is_file() and png_path.stat().st_size > 1000)

    def test_suite_b_manifest_pinned_to_5ns(self):
        pts = exp.plan_grid(REPO_ROOT / "experiments" / "cases" / "suite-b.json")
        self.assertEqual(len(pts), 96)
        delays = {
            p["manifest"]["interconnect"]["link_delay"]
            for p in pts
            if p["manifest"]["architecture"] == "chiplet_naive"
        }
        self.assertEqual(delays, {"5ns"})
        xbar_count = sum(1 for p in pts if p["manifest"]["architecture"] == "crossbar")
        self.assertEqual(xbar_count, 48)

    def test_heatmap_card_and_spec_support(self):
        board = eg.ExcalidrawBoard(1200, "Heatmap Test", "Subtitle")
        board.add_heatmap_card(
            "hm1", 34.0, 140.0, 600.0, 380.0,
            title="Queue asymmetry",
            x_labels=["2", "4", "8"],
            y_labels=["8", "4", "2"],
            values=[[6.2, 6.8, "FAIL"], [5.1, "MISS", 6.5], [4.0, None, 5.9]],
            x_label="req_queue_size", y_label="respQ",
        )
        doc, cw, ch = board.finish()
        self.assertEqual(doc["type"], "excalidraw")
        self.assertEqual(doc["version"], 2)
        texts = {e["id"]: e["text"] for e in doc["elements"] if e["type"] == "text"}
        self.assertEqual(texts["hm1-t-0-2"], "×")
        self.assertEqual(texts["hm1-t-1-1"], "·")
        self.assertEqual(texts["hm1-t-2-1"], "—")
        if eg.can_render_png():
            with tempfile.TemporaryDirectory() as tmp:
                _, png = eg.write_board(doc, cw, ch, pathlib.Path(tmp) / "hm", render_png=True)
                self.assertTrue(png.is_file() and png.stat().st_size > 1000)

    def test_suite_c_bar_summary_includes_winning_params_and_npu_p95(self):
        slices = {
            ("Attention", "ddr4"): [
                # Intentionally put larger respQ first to verify deterministic min-slot tie-break
                {
                    "cid": "bw-bigq", "bw": "32GiB/s", "delay": "5ns", "rq": 8, "rsq": 16, "slots": 24,
                    "label": "32G 8/16", "aggregate_throughput": 5.66, "npu_throughput": 7.07,
                    "dsp_p95_read_ns": 157.0, "mcu_p95_read_ns": 184.0, "npu_p95_read_ns": 246.0,
                },
                {
                    "cid": "bw-minq", "bw": "32GiB/s", "delay": "5ns", "rq": 8, "rsq": 4, "slots": 12,
                    "label": "32G 8/4", "aggregate_throughput": 5.66, "npu_throughput": 7.07,
                    "dsp_p95_read_ns": 157.0, "mcu_p95_read_ns": 184.0, "npu_p95_read_ns": 246.0,
                },
                {
                    "cid": "lat-minq", "bw": "4GiB/s", "delay": "5ns", "rq": 4, "rsq": 4, "slots": 8,
                    "label": "4G 4/4", "aggregate_throughput": 3.90, "npu_throughput": 3.57,
                    "dsp_p95_read_ns": 102.0, "mcu_p95_read_ns": 549.0, "npu_p95_read_ns": 503.0,
                },
            ]
        }
        refs = {
            ("Attention", "ddr4"): {
                "cid": "xbar-ref", "aggregate_throughput": 5.71, "npu_throughput": 7.30,
                "dsp_p95_read_ns": 163.0, "mcu_p95_read_ns": 231.0, "npu_p95_read_ns": 258.0,
            }
        }
        doc, cw, ch = eg._build_suite_c_bar_board(
            ["Attention"], ["ddr4"], slices, refs, exp.pareto_frontier_indices,
        )
        self.assertEqual(doc["type"], "excalidraw")
        self.assertEqual(doc["version"], 2)
        # Vertical two-column-report layout: compact width, taller than wide
        self.assertLessEqual(cw, 960)
        self.assertGreater(ch, cw)
        elems = {e["id"]: e for e in doc["elements"]}
        self.assertIn("sc-param-cell-maxbw-0", elems)
        self.assertIn("sc-param-cell-minlat-0", elems)
        self.assertEqual(elems["sc-param-bw-maxbw-0"]["text"], "32 GiB/s")
        self.assertEqual(elems["sc-param-q-maxbw-0"]["text"], "req 8 / resp 4")
        self.assertEqual(elems["sc-param-bw-minlat-0"]["text"], "4 GiB/s")
        self.assertEqual(elems["sc-param-q-minlat-0"]["text"], "req 4 / resp 4")
        self.assertEqual(elems["sc-param-cell-maxbw-0"]["customData"]["configurationId"], "bw-minq")
        self.assertEqual(elems["sc-param-cell-maxbw-0"]["customData"]["tiedCount"], 2)
        self.assertIn("sc-bar-npu-p95-title", elems)
        self.assertEqual(elems["sc-bar-npu-p95-title"]["text"], "NPU p95 read latency")

    def test_suite_c_manifest_c1_all_workloads(self):
        pts = exp.plan_grid(REPO_ROOT / "experiments" / "cases" / "chiplet-naive-grid-search.json")
        self.assertEqual(len(pts), 520)
        mems = {p["manifest"]["memory"] for p in pts}
        self.assertEqual(mems, {"ddr4", "hbm2"})
        workloads = {exp.grid_workload_label(p["manifest"]["workload"]) for p in pts}
        self.assertEqual(workloads, {"synthetic", "convolution (large)", "attention", "gemm (large)"})
        xbar_count = sum(1 for p in pts if p["manifest"]["architecture"] == "crossbar")
        self.assertEqual(xbar_count, 8)
        self.assertEqual(eg._short_wl_mem("Convolution · large", "ddr4"), "Conv(L) · DDR4")
        self.assertEqual(eg._short_wl_mem("GEMM · large", "hbm2"), "GEMM(L) · HBM2")
        self.assertEqual(eg._short_wl_mem("Synthetic", "ddr4"), "Synth · DDR4")

    def test_plot_summary_routes_through_excalidraw(self):
        # Verify experiments.py no longer uses raw Matplotlib figure helpers for suites
        self.assertFalse(hasattr(exp, "_plot_pareto_panel"))
        self.assertFalse(hasattr(exp, "render_grid_metric"))
        self.assertTrue(callable(exp.plot_summary))
        self.assertTrue(callable(exp.plot_grid))


if __name__ == "__main__":
    unittest.main()
