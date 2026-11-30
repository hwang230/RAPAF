from m5.params import *
from m5.objects.ClockedObject import ClockedObject


class ChipletLink(ClockedObject):
    type = "ChipletLink"
    cxx_header = "configuration/interconnect/chiplet_link.hh"
    cxx_class = "gem5::ChipletLink"

    cpu_side_port = ResponsePort("Receives requests, sends responses")
    mem_side_port = RequestPort("Sends requests, receives responses")

    link_delay = Param.Latency("5ns", "Fixed die-to-die crossing time")
    link_bandwidth = Param.MemoryBandwidth("16GiB/s", "Link throughput")
    req_queue_size = Param.Unsigned(16, "Requests that can wait")
    resp_queue_size = Param.Unsigned(16, "Responses that can wait")
    flow_control = Param.String("none", "none now; credit reserved")
    ranges = VectorParam.AddrRange([AllMemory], "Addresses passed through")


