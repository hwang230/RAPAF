from m5.objects.ClockedObject import ClockedObject
from m5.params import *
from m5.proxy import *


class SlmInitiator(ClockedObject):
    """Schedule-driven SLM inference traffic initiator (prefill + decode)."""

    type = "SlmInitiator"
    cxx_header = "configuration/configurationA/slm_initiator.hh"
    cxx_class = "gem5::SlmInitiator"

    system = Param.System(Parent.any, "System containing this initiator")
    port = RequestPort("Timing request port to the memory hierarchy")
    coordinator = Param.TrafficRunCoordinator(
        NULL, "Optional multi-agent coordinator"
    )
    schedule_path = Param.String(
        "", "Path to flat TSV operator schedule (slm_ops.tsv)"
    )
    weight_base = Param.Addr(0x100000, "Aligned weight-window base address")
    weight_window_size = Param.Unsigned(
        0x800000, "Weight physical window size in bytes"
    )
    act_base = Param.Addr(0x900000, "Aligned activation-window base address")
    act_window_size = Param.Unsigned(
        0x200000, "Activation physical window size in bytes"
    )
    kv_base = Param.Addr(0xB00000, "Aligned KV-cache-window base address")
    kv_window_size = Param.Unsigned(
        0x300000, "KV-cache physical window size in bytes"
    )
    output_base = Param.Addr(0xE00000, "Aligned output-window base address")
    output_window_size = Param.Unsigned(
        0x200000, "Output physical window size in bytes"
    )
    request_size = Param.Unsigned(64, "Default bytes per request")
    cache_line_size = Param.Unsigned(64, "Maximum request/cache-line size")
    max_outstanding = Param.Unsigned(16, "Default max in-flight requests")
    request_spacing = Param.Latency("1ns", "Default accepted-send spacing")
    payload_seed = Param.Unsigned(0x51, "Deterministic payload seed")
    verify_mode = Param.String(
        "sampled", "Verification mode: sampled, none, or final"
    )
    sample_verify_count = Param.Unsigned(
        64, "Sentinel requests per stream in sampled verification mode"
    )
    timeout = Param.Latency("50ms", "Maximum simulated request-progress gap")
    summary_path = Param.String("npu_summary.json", "JSON result file path")
    backend = Param.String("simple", "Configuration metadata only")
    connection = Param.String("xbar", "Configuration metadata only")
    memory_settings = Param.String("", "Memory configuration metadata")
    crossbar_settings = Param.String("none", "Crossbar configuration metadata")
    model_name = Param.String("Qwen/Qwen2.5-0.5B", "SLM model metadata")
    phase_mode = Param.String("prefill_decode", "SLM phase mode metadata")
