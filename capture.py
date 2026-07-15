import time

from scapy.all import sniff

from flow_engine import FlowEngine


# Short timeout only for validation.
# We will choose production timeout behavior later.

FLOW_TIMEOUT = 10.0

EXPIRATION_CHECK_INTERVAL = 2.0

CAPTURE_INTERFACE = None


engine = FlowEngine(
    flow_timeout=FLOW_TIMEOUT
)

last_expiration_check = time.time()


def print_flow_summary(flow):
    """
    Print basic statistics for one finalized flow.
    """

    duration = (
        flow.last_seen
        - flow.start_time
    )


    print("\n========== FINALIZED FLOW ==========")

    print(
        f"Flow        : "
        f"{flow.src_ip}:{flow.src_port} -> "
        f"{flow.dst_ip}:{flow.dst_port}"
    )

    print(f"Protocol    : {flow.protocol}")

    print(f"Duration    : {duration:.6f} seconds")

    print(
        f"Packets     : "
        f"FWD={flow.forward_packets} | "
        f"BWD={flow.backward_packets}"
    )

    print(
        f"Bytes       : "
        f"FWD={flow.forward_bytes} | "
        f"BWD={flow.backward_bytes}"
    )

    print(
        f"IAT Counts  : "
        f"FLOW={len(flow.flow_iats)} | "
        f"FWD={len(flow.forward_iats)} | "
        f"BWD={len(flow.backward_iats)}"
    )

    print(
        f"TCP Flags   : "
        f"FIN={flow.fin_count} "
        f"SYN={flow.syn_count} "
        f"RST={flow.rst_count} "
        f"PSH={flow.psh_count} "
        f"ACK={flow.ack_count} "
        f"URG={flow.urg_count} "
        f"ECE={flow.ece_count} "
        f"CWR={flow.cwr_count}"
    )


def expire_inactive_flows():
    """
    Expire inactive flows and print their summaries.
    """

    expired_flows = engine.expire_flows()


    for flow in expired_flows:

        print_flow_summary(flow)


def handle_packet(packet):
    """
    Process every captured packet.
    """

    global last_expiration_check


    engine.process_packet(packet)


    current_time = time.time()


    if (
        current_time
        - last_expiration_check
        >= EXPIRATION_CHECK_INTERVAL
    ):

        expire_inactive_flows()

        last_expiration_check = current_time


def main():

    print("========== NETSEG LIVE CAPTURE ==========")

    print(f"Flow timeout: {FLOW_TIMEOUT} seconds")

    print("[+] Starting IPv4 packet capture...")

    print("[+] Press Ctrl+C to stop.\n")


    try:

        sniff(
            iface=CAPTURE_INTERFACE,
            prn=handle_packet,
            store=False,
            filter="ip",
        )


    except KeyboardInterrupt:

        print("\n[+] Capture stopped by user.")


    print("\n[+] Flushing remaining active flows...")


    remaining_flows = engine.flush_all()


    for flow in remaining_flows:

        print_flow_summary(flow)


    print(
        f"\n[+] Flushed "
        f"{len(remaining_flows)} active flows."
    )


    print("\n[+] Capture completed.")


if __name__ == "__main__":

    main()