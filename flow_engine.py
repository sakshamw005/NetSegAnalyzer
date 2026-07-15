import time

from dataclasses import dataclass, field
from typing import Optional

from scapy.layers.inet import IP, TCP, UDP


FLOW_TIMEOUT = 120.0

# CICFlowMeter activity timeout: 5,000,000 microseconds.
# Internally, FlowEngine stores timestamps in seconds.

ACTIVITY_TIMEOUT = 5.0


@dataclass
class FlowState:

    src_ip: str
    dst_ip: str

    src_port: int
    dst_port: int

    protocol: int

    start_time: float
    last_seen: float

    # -----------------------------------------
    # Packet / byte counters
    # -----------------------------------------

    forward_packets: int = 0
    backward_packets: int = 0

    forward_bytes: int = 0
    backward_bytes: int = 0

    # -----------------------------------------
    # Packet lengths
    # -----------------------------------------

    forward_packet_lengths: list = field(
        default_factory=list
    )

    backward_packet_lengths: list = field(
        default_factory=list
    )

    # -----------------------------------------
    # IATs
    # -----------------------------------------

    flow_iats: list = field(
        default_factory=list
    )

    forward_iats: list = field(
        default_factory=list
    )

    backward_iats: list = field(
        default_factory=list
    )

    last_forward_time: Optional[float] = None
    last_backward_time: Optional[float] = None

    # -----------------------------------------
    # Global TCP flag counters
    # -----------------------------------------

    fin_count: int = 0
    syn_count: int = 0
    rst_count: int = 0
    psh_count: int = 0
    ack_count: int = 0
    urg_count: int = 0
    ece_count: int = 0
    cwr_count: int = 0

    # -----------------------------------------
    # Directional flags
    # -----------------------------------------

    forward_psh_count: int = 0
    forward_urg_count: int = 0

    # -----------------------------------------
    # Directional header lengths
    # -----------------------------------------

    forward_header_length: int = 0
    backward_header_length: int = 0

    # -----------------------------------------
    # Initial TCP windows
    # -----------------------------------------

    init_window_forward: Optional[int] = None
    init_window_backward: Optional[int] = None

    # -----------------------------------------
    # Forward TCP data packets
    # -----------------------------------------

    forward_data_packets: int = 0

    # -----------------------------------------
    # Minimum forward TCP header size
    # -----------------------------------------

    min_forward_segment_size: Optional[int] = None

    # -----------------------------------------
    # Subflow tracking
    # -----------------------------------------

    subflow_count: int = 1

    # -----------------------------------------
    # Active / Idle tracking
    #
    # active_start:
    #     beginning of current active period
    #
    # active_end:
    #     latest packet timestamp in current
    #     active period
    #
    # active_periods:
    #     completed active durations in seconds
    #
    # idle_periods:
    #     completed idle durations in seconds
    # -----------------------------------------

    active_start: Optional[float] = None
    active_end: Optional[float] = None

    active_periods: list = field(
        default_factory=list
    )

    idle_periods: list = field(
        default_factory=list
    )


class FlowEngine:

    def __init__(
        self,
        flow_timeout=FLOW_TIMEOUT,
        activity_timeout=ACTIVITY_TIMEOUT,
    ):

        self.flow_timeout = flow_timeout

        self.activity_timeout = activity_timeout

        self.active_flows = {}


    @staticmethod
    def _extract_ports(packet):

        if TCP in packet:

            return (
                int(packet[TCP].sport),
                int(packet[TCP].dport),
            )

        if UDP in packet:

            return (
                int(packet[UDP].sport),
                int(packet[UDP].dport),
            )

        return 0, 0


    @staticmethod
    def _canonical_flow_key(
        src_ip,
        dst_ip,
        src_port,
        dst_port,
        protocol,
    ):

        endpoint_a = (
            src_ip,
            src_port,
        )

        endpoint_b = (
            dst_ip,
            dst_port,
        )


        if endpoint_a <= endpoint_b:

            return (
                endpoint_a,
                endpoint_b,
                protocol,
            )


        return (
            endpoint_b,
            endpoint_a,
            protocol,
        )


    @staticmethod
    def _get_header_length(packet):

        if TCP in packet:

            data_offset = packet[TCP].dataofs

            if data_offset is None:
                return 0

            return int(data_offset) * 4


        if UDP in packet:

            return 8


        if IP in packet:

            ihl = packet[IP].ihl

            if ihl is None:
                return 0

            return int(ihl) * 4


        return 0


    @staticmethod
    def _get_tcp_header_length(packet):

        if TCP not in packet:
            return None


        data_offset = packet[TCP].dataofs


        if data_offset is None:
            return None


        return int(data_offset) * 4


    @staticmethod
    def _get_tcp_payload_length(packet):

        if TCP not in packet:
            return 0


        return len(
            bytes(packet[TCP].payload)
        )


    def process_packet(self, packet):

        if IP not in packet:
            return None


        ip_layer = packet[IP]

        src_ip = ip_layer.src
        dst_ip = ip_layer.dst

        protocol = int(ip_layer.proto)

        src_port, dst_port = (
            self._extract_ports(packet)
        )

        timestamp = float(packet.time)

        packet_length = len(packet[IP])


        flow_key = self._canonical_flow_key(
            src_ip=src_ip,
            dst_ip=dst_ip,
            src_port=src_port,
            dst_port=dst_port,
            protocol=protocol,
        )


        flow = self.active_flows.get(flow_key)


        if flow is None:

            flow = FlowState(
                src_ip=src_ip,
                dst_ip=dst_ip,
                src_port=src_port,
                dst_port=dst_port,
                protocol=protocol,
                start_time=timestamp,
                last_seen=timestamp,
                active_start=timestamp,
                active_end=timestamp,
            )

            self.active_flows[flow_key] = flow


        is_forward = (
            src_ip == flow.src_ip
            and dst_ip == flow.dst_ip
            and src_port == flow.src_port
            and dst_port == flow.dst_port
        )


        self._update_flow(
            flow=flow,
            packet=packet,
            timestamp=timestamp,
            packet_length=packet_length,
            is_forward=is_forward,
        )


        return flow


    def _update_activity_state(
        self,
        flow,
        timestamp,
        previous_last_seen,
    ):
        """
        Update active/idle periods and subflow count.

        A packet gap strictly greater than activity_timeout
        starts a new activity period and a new subflow.
        """

        # First packet has already initialized activity state.

        if previous_last_seen is None:
            return


        gap = timestamp - previous_last_seen


        # Ignore out-of-order/equal timestamps for
        # activity-boundary calculations.

        if gap <= 0:
            return


        if gap > self.activity_timeout:

            # Complete previous active period.

            if (
                flow.active_start is not None
                and flow.active_end is not None
            ):

                active_duration = (
                    flow.active_end
                    - flow.active_start
                )

                if active_duration >= 0:

                    flow.active_periods.append(
                        active_duration
                    )


            # Record the packet gap as idle time.

            flow.idle_periods.append(gap)


            # Start new activity period.

            flow.active_start = timestamp
            flow.active_end = timestamp


            # Activity boundary also starts
            # another subflow.

            flow.subflow_count += 1


        else:

            if (
                flow.active_end is None
                or timestamp > flow.active_end
            ):

                flow.active_end = timestamp


    def _update_flow(
        self,
        flow,
        packet,
        timestamp,
        packet_length,
        is_forward,
    ):

        previous_last_seen = flow.last_seen


        # -----------------------------------------
        # Activity / Idle / Subflow state
        # -----------------------------------------

        self._update_activity_state(
            flow=flow,
            timestamp=timestamp,
            previous_last_seen=previous_last_seen,
        )


        # -----------------------------------------
        # Overall Flow IAT
        # -----------------------------------------

        if timestamp > previous_last_seen:

            flow.flow_iats.append(
                timestamp - previous_last_seen
            )


        flow.last_seen = max(
            flow.last_seen,
            timestamp,
        )


        # -----------------------------------------
        # Header length
        # -----------------------------------------

        header_length = (
            self._get_header_length(packet)
        )


        # -----------------------------------------
        # Forward direction
        # -----------------------------------------

        if is_forward:

            flow.forward_packets += 1

            flow.forward_bytes += packet_length

            flow.forward_packet_lengths.append(
                packet_length
            )

            flow.forward_header_length += (
                header_length
            )


            if flow.last_forward_time is not None:

                forward_iat = (
                    timestamp
                    - flow.last_forward_time
                )

                if forward_iat >= 0:

                    flow.forward_iats.append(
                        forward_iat
                    )


            if (
                flow.last_forward_time is None
                or timestamp > flow.last_forward_time
            ):

                flow.last_forward_time = timestamp


            if TCP in packet:

                flags = packet[TCP].flags


                if flags.P:

                    flow.forward_psh_count += 1


                if flags.U:

                    flow.forward_urg_count += 1


                if flow.init_window_forward is None:

                    flow.init_window_forward = int(
                        packet[TCP].window
                    )


                payload_length = (
                    self._get_tcp_payload_length(packet)
                )


                if payload_length > 0:

                    flow.forward_data_packets += 1


                tcp_header_length = (
                    self._get_tcp_header_length(packet)
                )


                if tcp_header_length is not None:

                    if (
                        flow.min_forward_segment_size is None
                        or tcp_header_length
                        < flow.min_forward_segment_size
                    ):

                        flow.min_forward_segment_size = (
                            tcp_header_length
                        )


        # -----------------------------------------
        # Backward direction
        # -----------------------------------------

        else:

            flow.backward_packets += 1

            flow.backward_bytes += packet_length

            flow.backward_packet_lengths.append(
                packet_length
            )

            flow.backward_header_length += (
                header_length
            )


            if flow.last_backward_time is not None:

                backward_iat = (
                    timestamp
                    - flow.last_backward_time
                )

                if backward_iat >= 0:

                    flow.backward_iats.append(
                        backward_iat
                    )


            if (
                flow.last_backward_time is None
                or timestamp > flow.last_backward_time
            ):

                flow.last_backward_time = timestamp


            if TCP in packet:

                if flow.init_window_backward is None:

                    flow.init_window_backward = int(
                        packet[TCP].window
                    )


        # -----------------------------------------
        # Global TCP flag counters
        # -----------------------------------------

        if TCP in packet:

            flags = packet[TCP].flags


            if flags.F:
                flow.fin_count += 1

            if flags.S:
                flow.syn_count += 1

            if flags.R:
                flow.rst_count += 1

            if flags.P:
                flow.psh_count += 1

            if flags.A:
                flow.ack_count += 1

            if flags.U:
                flow.urg_count += 1

            if flags.E:
                flow.ece_count += 1

            if flags.C:
                flow.cwr_count += 1


    @staticmethod
    def _finalize_activity_state(flow):
        """
        Finalize the current active period exactly once.

        This method is called immediately before a flow
        leaves active_flows.
        """

        if (
            flow.active_start is not None
            and flow.active_end is not None
        ):

            active_duration = (
                flow.active_end
                - flow.active_start
            )

            if active_duration >= 0:

                flow.active_periods.append(
                    active_duration
                )


        flow.active_start = None
        flow.active_end = None


    def expire_flows(
        self,
        current_time=None,
    ):

        if current_time is None:
            current_time = time.time()


        expired_keys = [
            key
            for key, flow
            in self.active_flows.items()
            if (
                current_time
                - flow.last_seen
                >= self.flow_timeout
            )
        ]


        expired_flows = []


        for key in expired_keys:

            flow = self.active_flows.pop(key)

            self._finalize_activity_state(flow)

            expired_flows.append(flow)


        return expired_flows


    def flush_all(self):

        flows = list(
            self.active_flows.values()
        )


        for flow in flows:

            self._finalize_activity_state(flow)


        self.active_flows.clear()


        return flows


    def active_flow_count(self):

        return len(self.active_flows)