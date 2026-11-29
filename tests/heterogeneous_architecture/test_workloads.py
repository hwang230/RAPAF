#!/usr/bin/env python3
"""Analytical unit tests for parameterized Convolution, GEMM, and Configuration A workloads."""

import math
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
MODULE_DIR = ROOT / "src" / "experiments" / "heterogeneous_architecture"
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from workloads import (
    CONVOLUTION_PRESETS,
    ELEMENT_BYTES,
    GEMM_PRESETS,
    KERNELS,
    NPU_PEAK_FLOPS,
    PRESET_SIZES,
    REQUEST_BYTES,
    ROLES,
    build_convolution_profile,
    build_gemm_profile,
    compute_stream_layout,
    profile_for_role,
    resolve_profiles,
)

DEFAULT_MEM_SIZE_BYTES = 16 * 1024 * 1024  # 16 MiB default in run_dsp.py
CACHE_LINE_SIZE = 64


def _stream_ranges_for_profile(profile, num_blocks):
    """Mirror run_dsp.py / SyntheticInitiatorBase address-range bounds."""
    streams = {"convolution": 2, "gemm": 2, "attention": 3, "rnn": 3}.get(
        profile.traffic_style, 1
    )
    bases = [profile.input_base, profile.aux_base, profile.state_base][:streams]
    if profile.traffic_style in KERNELS:
        counts = [
            profile.input_reads_per_block,
            profile.aux_reads_per_block,
            profile.state_reads_per_block,
        ][:streams]
        if not any(counts):
            counts = [
                (profile.reads_per_block + streams - 1 - i) // streams
                for i in range(streams)
            ]
        ranges = []
        for base, reqs in zip(bases, counts):
            end = (
                base
                + (num_blocks - 1) * profile.region_size
                + (reqs - 1) * profile.stride
                + profile.request_size
            )
            ranges.append((base, end))
        out_end = (
            profile.output_base
            + (num_blocks - 1) * profile.region_size
            + (profile.writes_per_block - 1) * profile.stride
            + profile.request_size
        )
        ranges.append((profile.output_base, out_end))
        return ranges

    in_end = profile.input_base + num_blocks * profile.reads_per_block * profile.request_size
    out_end = profile.output_base + num_blocks * profile.writes_per_block * profile.request_size
    return [(profile.input_base, in_end), (profile.output_base, out_end)]


def _assert_no_overlaps_and_aligned(test_case, profiles, default_blocks=20, mem_size=DEFAULT_MEM_SIZE_BYTES):
    occupied = []
    for role, profile in profiles.items():
        blocks = profile.work_blocks or default_blocks
        streams = {"convolution": 2, "gemm": 2, "attention": 3, "rnn": 3}.get(
            profile.traffic_style, 1
        )
        bases = [profile.input_base, profile.aux_base, profile.state_base][:streams]
        for base in bases + [profile.output_base]:
            test_case.assertEqual(
                base % CACHE_LINE_SIZE,
                0,
                f"{role}: base {hex(base)} is not cache-line aligned",
            )
        # For AI kernels, state_base must also be cache-line aligned even if unused
        if profile.traffic_style in KERNELS:
            test_case.assertEqual(profile.state_base % CACHE_LINE_SIZE, 0)
            # Check intra-stream block non-overlap
            max_reqs = max(
                profile.input_reads_per_block,
                profile.aux_reads_per_block,
                profile.state_reads_per_block,
                profile.writes_per_block,
            )
            min_span = (max_reqs - 1) * profile.stride + profile.request_size
            test_case.assertGreaterEqual(
                profile.region_size,
                min_span,
                f"{role}: region_size {profile.region_size} < per-block span {min_span}",
            )
        ranges = _stream_ranges_for_profile(profile, blocks)
        for idx, (start, end) in enumerate(ranges):
            test_case.assertLessEqual(
                end,
                mem_size,
                f"{role}: region [{hex(start)}, {hex(end)}) exceeds mem_size {hex(mem_size)}",
            )
            for other_start, other_end in ranges[:idx]:
                test_case.assertFalse(
                    start < other_end and other_start < end,
                    f"{role}: intra-role overlap [{hex(start)}, {hex(end)}) vs [{hex(other_start)}, {hex(other_end)})",
                )
            for other_start, other_end, owner in occupied:
                test_case.assertFalse(
                    start < other_end and other_start < end,
                    f"{role}: overlap with {owner} [{hex(start)}, {hex(end)}) vs [{hex(other_start)}, {hex(other_end)})",
                )
            occupied.append((start, end, role))


class TestProgressReport3Baselines(unittest.TestCase):
    """Exact reproduction of Progress Report 3 Table 1-3 analytical numbers."""

    def test_convolution_baseline_matches_progress_report_3(self):
        profiles = resolve_profiles(workload="ai_kernel", kernel="convolution")
        npu = profiles["npu"]
        dsp = profiles["dsp"]
        mcu = profiles["mcu"]

        self.assertEqual((npu.dimension0, npu.dimension1, npu.dimension2), (31, 32, 24))
        self.assertEqual(npu.output_channels, 32)
        self.assertEqual(npu.kernel_size, 3)
        self.assertEqual(npu.tile_size, 16)
        self.assertEqual(npu.work_blocks, 8)
        self.assertEqual(npu.input_reads_per_block, 243)
        self.assertEqual(npu.aux_reads_per_block, 108)
        self.assertEqual(npu.reads_per_block, 351)
        self.assertEqual(npu.writes_per_block, 128)
        self.assertEqual(npu.compute_delay, "1770ns")

        # Progress Report 3 Table 2: DSP=2 blocks, MCU=2 blocks, NPU=8 tiles
        dsp_blocks = mcu_blocks = 2
        total_reads = (
            npu.work_blocks * npu.reads_per_block
            + dsp_blocks * dsp.reads_per_block
            + mcu_blocks * mcu.reads_per_block
        )
        total_writes = (
            npu.work_blocks * npu.writes_per_block
            + dsp_blocks * dsp.writes_per_block
            + mcu_blocks * mcu.writes_per_block
        )
        total_payload = (
            npu.work_blocks * (npu.reads_per_block + npu.writes_per_block) * npu.request_size
            + dsp_blocks * (dsp.reads_per_block + dsp.writes_per_block) * dsp.request_size
            + mcu_blocks * (mcu.reads_per_block + mcu.writes_per_block) * mcu.request_size
        )
        self.assertEqual(total_reads, 2826)
        self.assertEqual(total_writes, 1042)
        self.assertEqual(total_payload, 247424)
        _assert_no_overlaps_and_aligned(self, profiles)

    def test_gemm_baseline_matches_progress_report_3(self):
        profiles = resolve_profiles(workload="ai_kernel", kernel="gemm")
        npu = profiles["npu"]
        dsp = profiles["dsp"]
        mcu = profiles["mcu"]

        self.assertEqual((npu.dimension0, npu.dimension1, npu.dimension2), (128, 128, 120))
        self.assertEqual(npu.tile_size, 16)
        self.assertEqual(npu.work_blocks, 64)
        self.assertEqual(npu.input_reads_per_block, 60)
        self.assertEqual(npu.aux_reads_per_block, 60)
        self.assertEqual(npu.reads_per_block, 120)
        self.assertEqual(npu.writes_per_block, 8)
        self.assertEqual(npu.compute_delay, "62ns")

        # Progress Report 3 Table 3: DSP=2 blocks, MCU=2 blocks, NPU=64 tiles
        dsp_blocks = mcu_blocks = 2
        total_reads = (
            npu.work_blocks * npu.reads_per_block
            + dsp_blocks * dsp.reads_per_block
            + mcu_blocks * mcu.reads_per_block
        )
        total_writes = (
            npu.work_blocks * npu.writes_per_block
            + dsp_blocks * dsp.writes_per_block
            + mcu_blocks * mcu.writes_per_block
        )
        total_payload = (
            npu.work_blocks * (npu.reads_per_block + npu.writes_per_block) * npu.request_size
            + dsp_blocks * (dsp.reads_per_block + dsp.writes_per_block) * dsp.request_size
            + mcu_blocks * (mcu.reads_per_block + mcu.writes_per_block) * mcu.request_size
        )
        self.assertEqual(total_reads, 7698)
        self.assertEqual(total_writes, 530)
        self.assertEqual(total_payload, 526464)
        _assert_no_overlaps_and_aligned(self, profiles)


class TestParameterizedConvolution(unittest.TestCase):
    def test_custom_dimensions_recompute_all_derived_fields(self):
        p = build_convolution_profile(height=64, width=64, cin=64, cout=128, kernel=3, tile=16)
        expected_in_reqs = math.ceil((18 * 18 * 64 * ELEMENT_BYTES) / REQUEST_BYTES)
        expected_w_reqs = math.ceil((9 * 64 * 16 * ELEMENT_BYTES) / REQUEST_BYTES)
        expected_out_reqs = math.ceil((16 * 16 * 16 * ELEMENT_BYTES) / REQUEST_BYTES)
        expected_blocks = math.ceil(64 / 16) * math.ceil(64 / 16) * math.ceil(128 / 16)
        expected_flops = 2 * 16 * 16 * 16 * 9 * 64
        expected_delay = math.ceil(expected_flops * 1e9 / NPU_PEAK_FLOPS)

        self.assertEqual(p.input_reads_per_block, expected_in_reqs)
        self.assertEqual(p.aux_reads_per_block, expected_w_reqs)
        self.assertEqual(p.reads_per_block, expected_in_reqs + expected_w_reqs)
        self.assertEqual(p.writes_per_block, expected_out_reqs)
        self.assertEqual(p.work_blocks, expected_blocks)
        self.assertEqual(p.compute_delay, f"{expected_delay}ns")
        self.assertGreaterEqual(p.region_size, expected_in_reqs * REQUEST_BYTES)

        profiles = resolve_profiles(
            "ai_kernel", "convolution",
            initiators={"npu": {"height": 64, "width": 64, "cin": 64, "cout": 128}},
        )
        # 64x64x64->128 needs >16 MiB, verify zero overlaps inside 32 MiB
        _assert_no_overlaps_and_aligned(self, profiles, mem_size=32 * 1024 * 1024)

    def test_manifest_dimension_aliases_trigger_dynamic_recompute(self):
        direct = build_convolution_profile(height=48, width=48, cin=48, cout=64, kernel=5, tile=16)
        via_friendly = profile_for_role(
            "npu", "ai_kernel", "convolution",
            height=48, width=48, cin=48, cout=64, filter_size=5, tile=16,
        )
        via_manifest_kernel_key = resolve_profiles(
            "ai_kernel", "convolution",
            initiators={"npu": {
                "height": 48, "width": 48, "cin": 48, "cout": 64, "kernel": 5, "tile": 16,
            }},
        )["npu"]
        via_dim_fields = profile_for_role(
            "npu", "ai_kernel", "convolution",
            dimension0=48, dimension1=48, dimension2=48,
            output_channels=64, kernel_size=5, tile_size=16,
        )
        self.assertEqual(direct, via_friendly)
        self.assertEqual(direct, via_manifest_kernel_key)
        self.assertEqual(direct, via_dim_fields)

    def test_strided_convolution_patch_and_output_shape(self):
        p = build_convolution_profile(
            height=56, width=56, cin=32, cout=64, kernel=3, tile=16, conv_stride=2
        )
        # Output is 28x28x64 -> 2*2*4 = 16 tiles
        self.assertEqual(p.work_blocks, 16)
        # Input patch span = (16 - 1) * 2 + 3 = 33 -> 33*33*32 elements
        self.assertEqual(p.traffic_model["input_patch_elements"], 33 * 33 * 32)
        self.assertEqual(p.traffic_model["output_shape"], [28, 28, 64])

    def test_convolution_presets_monotonic_and_fit_default_memory(self):
        payloads = []
        outstanding = []
        for size in PRESET_SIZES:
            profiles = resolve_profiles("ai_kernel", "convolution", preset=size)
            npu = profiles["npu"]
            self.assertEqual(npu.traffic_model["preset"], size)
            payloads.append(npu.traffic_model["total_payload_bytes"])
            outstanding.append(npu.max_outstanding)
            _assert_no_overlaps_and_aligned(self, profiles, mem_size=DEFAULT_MEM_SIZE_BYTES)
        self.assertLess(payloads[0], payloads[1])
        self.assertLess(payloads[1], payloads[2])
        self.assertLess(outstanding[0], outstanding[1])
        self.assertLess(outstanding[1], outstanding[2])

    def test_preset_with_override(self):
        p = build_convolution_profile(preset="medium", cout=96, max_outstanding=24)
        self.assertEqual(p.dimension0, CONVOLUTION_PRESETS["medium"]["height"])
        self.assertEqual(p.output_channels, 96)
        self.assertEqual(p.max_outstanding, 24)
        self.assertEqual(p.work_blocks, 2 * 2 * 6)


class TestParameterizedGemm(unittest.TestCase):
    def test_custom_dimensions_recompute_all_derived_fields(self):
        p = build_gemm_profile(m=384, n=256, k=512, tile=32)
        expected_a = math.ceil((32 * 512 * ELEMENT_BYTES) / REQUEST_BYTES)
        expected_b = math.ceil((512 * 32 * ELEMENT_BYTES) / REQUEST_BYTES)
        expected_c = math.ceil((32 * 32 * ELEMENT_BYTES) / REQUEST_BYTES)
        expected_blocks = math.ceil(384 / 32) * math.ceil(256 / 32)
        expected_flops = 2 * 32 * 32 * 512
        expected_delay = math.ceil(expected_flops * 1e9 / NPU_PEAK_FLOPS)

        self.assertEqual(p.input_reads_per_block, expected_a)
        self.assertEqual(p.aux_reads_per_block, expected_b)
        self.assertEqual(p.reads_per_block, expected_a + expected_b)
        self.assertEqual(p.writes_per_block, expected_c)
        self.assertEqual(p.work_blocks, expected_blocks)
        self.assertEqual(p.compute_delay, f"{expected_delay}ns")
        self.assertGreaterEqual(p.region_size, max(expected_a, expected_b, expected_c) * REQUEST_BYTES)

        profiles = resolve_profiles(
            "ai_kernel", "gemm",
            initiators={"npu": {"m": 384, "n": 256, "k": 512, "tile": 32}},
        )
        _assert_no_overlaps_and_aligned(self, profiles, mem_size=32 * 1024 * 1024)

    def test_manifest_dimension_aliases_trigger_dynamic_recompute(self):
        direct = build_gemm_profile(m=256, n=512, k=192, tile=32)
        via_friendly = profile_for_role(
            "npu", "ai_kernel", "gemm", m=256, n=512, k=192, tile=32
        )
        via_dim_fields = profile_for_role(
            "npu", "ai_kernel", "gemm",
            dimension0=256, dimension1=512, dimension2=192, tile_size=32,
        )
        self.assertEqual(direct, via_friendly)
        self.assertEqual(direct, via_dim_fields)

    def test_gemm_presets_monotonic_and_fit_default_memory(self):
        payloads = []
        outstanding = []
        for size in PRESET_SIZES:
            profiles = resolve_profiles("ai_kernel", "gemm", preset=size)
            npu = profiles["npu"]
            self.assertEqual(npu.traffic_model["preset"], size)
            payloads.append(npu.traffic_model["total_payload_bytes"])
            outstanding.append(npu.max_outstanding)
            _assert_no_overlaps_and_aligned(self, profiles, mem_size=DEFAULT_MEM_SIZE_BYTES)
        self.assertLess(payloads[0], payloads[1])
        self.assertLess(payloads[1], payloads[2])
        self.assertLess(outstanding[0], outstanding[1])
        self.assertLess(outstanding[1], outstanding[2])

    def test_operational_intensity_scales_with_tile_size(self):
        p16 = build_gemm_profile(m=256, n=256, k=256, tile=16)
        p32 = build_gemm_profile(m=256, n=256, k=256, tile=32)
        # GotoBLAS blocking law: doubling tile size nearly doubles operational intensity
        self.assertGreater(
            p32.traffic_model["operational_intensity_flops_per_byte"],
            1.8 * p16.traffic_model["operational_intensity_flops_per_byte"],
        )

    def test_preset_via_initiator_manifest_dict(self):
        profiles = resolve_profiles(
            "ai_kernel", "gemm", initiators={"npu": {"preset": "large"}}
        )
        expected = build_gemm_profile(preset="large")
        self.assertEqual(profiles["npu"], expected)


class TestSyntheticAndValidation(unittest.TestCase):
    def test_synthetic_profiles_non_overlapping(self):
        profiles = resolve_profiles("synthetic")
        self.assertEqual(tuple(profiles.keys()), ROLES)
        _assert_no_overlaps_and_aligned(self, profiles)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            build_convolution_profile(height=0)
        with self.assertRaises(ValueError):
            build_convolution_profile(preset="giant")
        with self.assertRaises(ValueError):
            build_gemm_profile(k=-16)
        with self.assertRaises(ValueError):
            build_gemm_profile(preset="xl")
        with self.assertRaises(ValueError):
            profile_for_role("npu", "ai_kernel", "gemm", m=256, dimension0=128)
        with self.assertRaises(ValueError):
            compute_stream_layout(10, 10, 4, 2, request_size=48, cache_line_size=64)

    def test_large_scale_no_overlap_with_64mib(self):
        conv_huge = resolve_profiles(
            "ai_kernel", "convolution",
            initiators={"npu": {"height": 112, "width": 112, "cin": 64, "cout": 64}},
        )
        _assert_no_overlaps_and_aligned(self, conv_huge, mem_size=64 * 1024 * 1024)

        gemm_huge = resolve_profiles(
            "ai_kernel", "gemm",
            initiators={"npu": {"m": 1024, "n": 1024, "k": 256, "tile": 32}},
        )
        _assert_no_overlaps_and_aligned(self, gemm_huge, mem_size=64 * 1024 * 1024)


if __name__ == "__main__":
    unittest.main()
