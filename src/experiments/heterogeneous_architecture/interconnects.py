"""Interconnect construction independent of workloads and memory targets."""

from m5.objects import NoncoherentXBar


class NoncoherentXBarInterconnect:
    name = "baseline_noncoherent_xbar"

    def __init__(self, width=16, frontend_latency=1, forward_latency=1,
                 response_latency=1):
        self.width = width
        self.frontend_latency = frontend_latency
        self.forward_latency = forward_latency
        self.response_latency = response_latency
        self.xbar = None

    def build(self, system):
        self.xbar = NoncoherentXBar(width=self.width,
                                    frontend_latency=self.frontend_latency,
                                    forward_latency=self.forward_latency,
                                    response_latency=self.response_latency)
        system.xbar = self.xbar
        return self.xbar

    def connect_upstream(self, port):
        self.xbar.cpu_side_ports = port

    def connect_downstream(self, port):
        self.xbar.mem_side_ports = port

    @property
    def metadata(self):
        return {"name": self.name, "type": "NoncoherentXBar",
                "width_bytes": self.width,
                "frontend_latency": self.frontend_latency,
                "forward_latency": self.forward_latency,
                "response_latency": self.response_latency}

class NaiveChipletInterconnect:
    """Die 0 crossbar -> ChipletLink -> die 1 crossbar (no credit flow control).

    The link has a fixed delay, a bandwidth limit and finite queues. When a
    queue is full it refuses the packet and the sender retries.
    """

    name = "chiplet_naive"

    def __init__(self, width=16, frontend_latency=1, forward_latency=1,
                 response_latency=1, link_delay="5ns",
                 link_bandwidth="16GiB/s", req_queue_size=16,
                 resp_queue_size=16, flow_control="none"):
        if flow_control != "none":
            raise ValueError(
                f"unsupported chiplet_naive flow_control: {flow_control!r} "
                "(only 'none' is implemented)"
            )
        req_queue_size = int(req_queue_size)
        resp_queue_size = int(resp_queue_size)
        if req_queue_size <= 0:
            raise ValueError("chiplet_naive req_queue_size must be positive")
        if resp_queue_size <= 0:
            raise ValueError("chiplet_naive resp_queue_size must be positive")
        self.width = width
        self.frontend_latency = frontend_latency
        self.forward_latency = forward_latency
        self.response_latency = response_latency
        self.link_delay = link_delay
        self.link_bandwidth = link_bandwidth
        self.req_queue_size = req_queue_size
        self.resp_queue_size = resp_queue_size
        self.flow_control = flow_control
        self.die0_xbar = None
        self.die1_xbar = None
        self.link = None

    def build(self, system):
        # imported here so that --connection=xbar still works on a gem5
        # binary that was built without ChipletLink
        from m5.objects import ChipletLink

        xbar_options = dict(width=self.width,
                            frontend_latency=self.frontend_latency,
                            forward_latency=self.forward_latency,
                            response_latency=self.response_latency)
        system.die0_xbar = NoncoherentXBar(**xbar_options)
        system.die1_xbar = NoncoherentXBar(**xbar_options)
        system.chiplet_link = ChipletLink(
            link_delay=self.link_delay,
            link_bandwidth=self.link_bandwidth,
            req_queue_size=self.req_queue_size,
            resp_queue_size=self.resp_queue_size,
            flow_control=self.flow_control)

        
        system.die0_xbar.mem_side_ports = system.chiplet_link.cpu_side_port
        system.chiplet_link.mem_side_port = system.die1_xbar.cpu_side_ports

        self.die0_xbar = system.die0_xbar
        self.die1_xbar = system.die1_xbar
        self.link = system.chiplet_link
        return self.die0_xbar

    @property
    def cpu_side_ports(self):
        return self.die0_xbar.cpu_side_ports

    def connect_downstream(self, port):
        self.die1_xbar.mem_side_ports = port

    @property
    def metadata(self):
        return {"name": self.name, "type": "NaiveChipletInterconnect",
                "implementation": "die0 xbar -> ChipletLink -> die1 xbar",
                "width_bytes": self.width,
                "frontend_latency": self.frontend_latency,
                "forward_latency": self.forward_latency,
                "response_latency": self.response_latency,
                "link_delay": self.link_delay,
                "link_bandwidth": self.link_bandwidth,
                "req_queue_size": self.req_queue_size,
                "resp_queue_size": self.resp_queue_size,
                "flow_control": self.flow_control}

class CreditBasedChipletInterconnect:
    """UNIMPLEMENTED placeholder: this builds a single crossbar, not a chiplet
    network. Topology and buffer_depth are only recorded as metadata. Do not
    report its results as chiplet results; use --connection=chiplet_naive.

    Original description: timing-modelled credit fabric for topology comparisons.

    The current prototype uses gem5's timing crossbar as the packet switch,
    while exposing the chiplet-level knobs and topology in the resolved
    configuration.  The initiator outstanding limit supplies endpoint credit
    pressure; a native multi-router credit network can replace this adapter
    without changing workloads or memory targets.
    """

    def __init__(self, topology="star", width=16, link_latency=1,
                 router_latency=1, buffer_depth=8):
        if topology not in ("star", "mesh_xy"):
            raise ValueError("chiplet topology must be star or mesh_xy")
        self.topology = topology
        self.width = int(width)
        self.link_latency = int(link_latency)
        self.router_latency = int(router_latency)
        self.buffer_depth = int(buffer_depth)
        self.xbar = None

    def build(self, system):
        self.xbar = NoncoherentXBar(
            width=self.width,
            frontend_latency=self.router_latency,
            forward_latency=self.link_latency,
            response_latency=self.link_latency,
        )
        system.chiplet_interconnect = self.xbar
        return self.xbar

    @property
    def cpu_side_ports(self):
        return self.xbar.cpu_side_ports

    def connect_downstream(self, port):
        self.xbar.mem_side_ports = port

    @property
    def metadata(self):
        return {
            "name": f"credit_chiplet_{self.topology}",
            "type": "CreditBasedChipletInterconnect",
            "implementation": "timing-modelled credit fabric",
            "topology": self.topology,
            "width_bytes": self.width,
            "link_latency": self.link_latency,
            "router_latency": self.router_latency,
            "buffer_depth": self.buffer_depth,
            "flow_control": "endpoint-credit-limited",
        }
