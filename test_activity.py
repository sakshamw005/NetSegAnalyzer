from scapy.layers.inet import IP, TCP
from flow_engine import FlowEngine

engine = FlowEngine(activity_timeout=5.0)

timestamps = [0.0, 1.0, 7.0, 8.0]

for t in timestamps:
    packet = (
        IP(src="10.0.0.1", dst="10.0.0.2")
        / TCP(sport=50000, dport=443, flags="A")
    )
    packet.time = t
    engine.process_packet(packet)

flow = engine.flush_all()[0]

print("Subflows      :", flow.subflow_count)
print("Active periods:", flow.active_periods)
print("Idle periods  :", flow.idle_periods)