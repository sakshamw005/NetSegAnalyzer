import math

import numpy as np


FEATURE_COLUMNS = [
    "Destination Port",
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Fwd Packet Length Max",
    "Fwd Packet Length Min",
    "Fwd Packet Length Mean",
    "Fwd Packet Length Std",
    "Bwd Packet Length Max",
    "Bwd Packet Length Min",
    "Bwd Packet Length Mean",
    "Bwd Packet Length Std",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Flow IAT Mean",
    "Flow IAT Std",
    "Flow IAT Max",
    "Flow IAT Min",
    "Fwd IAT Total",
    "Fwd IAT Mean",
    "Fwd IAT Std",
    "Fwd IAT Max",
    "Fwd IAT Min",
    "Bwd IAT Total",
    "Bwd IAT Mean",
    "Bwd IAT Std",
    "Bwd IAT Max",
    "Bwd IAT Min",
    "Fwd PSH Flags",
    "Fwd URG Flags",
    "Fwd Header Length",
    "Bwd Header Length",
    "Fwd Packets/s",
    "Bwd Packets/s",
    "Min Packet Length",
    "Max Packet Length",
    "Packet Length Mean",
    "Packet Length Std",
    "Packet Length Variance",
    "FIN Flag Count",
    "SYN Flag Count",
    "RST Flag Count",
    "PSH Flag Count",
    "ACK Flag Count",
    "URG Flag Count",
    "CWE Flag Count",
    "ECE Flag Count",
    "Down/Up Ratio",
    "Average Packet Size",
    "Avg Fwd Segment Size",
    "Avg Bwd Segment Size",
    "Subflow Fwd Packets",
    "Subflow Fwd Bytes",
    "Subflow Bwd Packets",
    "Subflow Bwd Bytes",
    "Init_Win_bytes_forward",
    "Init_Win_bytes_backward",
    "act_data_pkt_fwd",
    "min_seg_size_forward",
    "Active Mean",
    "Active Std",
    "Active Max",
    "Active Min",
    "Idle Mean",
    "Idle Std",
    "Idle Max",
    "Idle Min",
]


def safe_mean(values):

    if not values:
        return 0.0

    return float(np.mean(values))


def safe_std(values):

    if not values:
        return 0.0

    return float(np.std(values))


def safe_variance(values):

    if not values:
        return 0.0

    return float(np.var(values))


def safe_max(values):

    if not values:
        return 0.0

    return float(max(values))


def safe_min(values):

    if not values:
        return 0.0

    return float(min(values))


def safe_sum(values):

    if not values:
        return 0.0

    return float(sum(values))


def safe_divide(
    numerator,
    denominator,
):

    if denominator == 0:
        return 0.0

    return float(
        numerator / denominator
    )


def seconds_to_microseconds(value):

    return float(
        value * 1_000_000.0
    )


def convert_times_to_microseconds(values):

    return [
        seconds_to_microseconds(value)
        for value in values
    ]


def sanitize_feature_value(value):

    value = float(value)

    if math.isnan(value):
        return 0.0

    if math.isinf(value):
        return 0.0

    return value


def extract_features(flow):
    """
    Convert a finalized FlowState into the exact
    69-feature schema used by the trained models.

    Flow timestamps and durations are stored internally
    in seconds.

    CICIDS time features are generated in microseconds.
    """

    # -----------------------------------------
    # Duration
    # -----------------------------------------

    duration_seconds = max(
        0.0,
        flow.last_seen - flow.start_time,
    )

    duration_us = seconds_to_microseconds(
        duration_seconds
    )


    # -----------------------------------------
    # IAT values
    # -----------------------------------------

    flow_iats_us = convert_times_to_microseconds(
        flow.flow_iats
    )

    forward_iats_us = convert_times_to_microseconds(
        flow.forward_iats
    )

    backward_iats_us = convert_times_to_microseconds(
        flow.backward_iats
    )


    # -----------------------------------------
    # Packet lengths
    # -----------------------------------------

    forward_lengths = (
        flow.forward_packet_lengths
    )

    backward_lengths = (
        flow.backward_packet_lengths
    )

    all_packet_lengths = (
        forward_lengths
        + backward_lengths
    )


    # -----------------------------------------
    # Packet / byte totals
    # -----------------------------------------

    total_packets = (
        flow.forward_packets
        + flow.backward_packets
    )

    total_bytes = (
        flow.forward_bytes
        + flow.backward_bytes
    )


    # -----------------------------------------
    # Rates
    #
    # CICIDS rate features use seconds.
    # -----------------------------------------

    flow_bytes_per_second = safe_divide(
        total_bytes,
        duration_seconds,
    )

    flow_packets_per_second = safe_divide(
        total_packets,
        duration_seconds,
    )

    forward_packets_per_second = safe_divide(
        flow.forward_packets,
        duration_seconds,
    )

    backward_packets_per_second = safe_divide(
        flow.backward_packets,
        duration_seconds,
    )


    # -----------------------------------------
    # Forward packet-length statistics
    # -----------------------------------------

    fwd_length_max = safe_max(
        forward_lengths
    )

    fwd_length_min = safe_min(
        forward_lengths
    )

    fwd_length_mean = safe_mean(
        forward_lengths
    )

    fwd_length_std = safe_std(
        forward_lengths
    )


    # -----------------------------------------
    # Backward packet-length statistics
    # -----------------------------------------

    bwd_length_max = safe_max(
        backward_lengths
    )

    bwd_length_min = safe_min(
        backward_lengths
    )

    bwd_length_mean = safe_mean(
        backward_lengths
    )

    bwd_length_std = safe_std(
        backward_lengths
    )


    # -----------------------------------------
    # Overall packet-length statistics
    # -----------------------------------------

    packet_length_min = safe_min(
        all_packet_lengths
    )

    packet_length_max = safe_max(
        all_packet_lengths
    )

    packet_length_mean = safe_mean(
        all_packet_lengths
    )

    packet_length_std = safe_std(
        all_packet_lengths
    )

    packet_length_variance = safe_variance(
        all_packet_lengths
    )


    # -----------------------------------------
    # Average packet / segment sizes
    # -----------------------------------------

    average_packet_size = safe_divide(
        total_bytes,
        total_packets,
    )

    average_forward_segment_size = safe_divide(
        flow.forward_bytes,
        flow.forward_packets,
    )

    average_backward_segment_size = safe_divide(
        flow.backward_bytes,
        flow.backward_packets,
    )


    # -----------------------------------------
    # Down / Up ratio
    # -----------------------------------------

    down_up_ratio = safe_divide(
        flow.backward_packets,
        flow.forward_packets,
    )


    # -----------------------------------------
    # Initial TCP windows
    # -----------------------------------------

    init_window_forward = (
        flow.init_window_forward
        if flow.init_window_forward is not None
        else -1
    )

    init_window_backward = (
        flow.init_window_backward
        if flow.init_window_backward is not None
        else -1
    )


    # -----------------------------------------
    # Minimum forward segment size
    # -----------------------------------------

    min_forward_segment_size = (
        flow.min_forward_segment_size
        if flow.min_forward_segment_size is not None
        else 0
    )


    # -----------------------------------------
    # Subflow features
    # -----------------------------------------

    subflow_count = max(
        1,
        flow.subflow_count,
    )

    subflow_forward_packets = safe_divide(
        flow.forward_packets,
        subflow_count,
    )

    subflow_forward_bytes = safe_divide(
        flow.forward_bytes,
        subflow_count,
    )

    subflow_backward_packets = safe_divide(
        flow.backward_packets,
        subflow_count,
    )

    subflow_backward_bytes = safe_divide(
        flow.backward_bytes,
        subflow_count,
    )


    # -----------------------------------------
    # Active / Idle features
    #
    # FlowState stores durations in seconds.
    # CICIDS time features use microseconds.
    # -----------------------------------------

    active_periods_us = convert_times_to_microseconds(
        flow.active_periods
    )

    idle_periods_us = convert_times_to_microseconds(
        flow.idle_periods
    )

    active_mean = safe_mean(
        active_periods_us
    )

    active_std = safe_std(
        active_periods_us
    )

    active_max = safe_max(
        active_periods_us
    )

    active_min = safe_min(
        active_periods_us
    )

    idle_mean = safe_mean(
        idle_periods_us
    )

    idle_std = safe_std(
        idle_periods_us
    )

    idle_max = safe_max(
        idle_periods_us
    )

    idle_min = safe_min(
        idle_periods_us
    )


    # -----------------------------------------
    # Exact 69-feature dictionary
    # -----------------------------------------

    features = {

        "Destination Port":
            flow.dst_port,

        "Flow Duration":
            duration_us,

        "Total Fwd Packets":
            flow.forward_packets,

        "Total Backward Packets":
            flow.backward_packets,

        "Total Length of Fwd Packets":
            flow.forward_bytes,

        "Total Length of Bwd Packets":
            flow.backward_bytes,

        "Fwd Packet Length Max":
            fwd_length_max,

        "Fwd Packet Length Min":
            fwd_length_min,

        "Fwd Packet Length Mean":
            fwd_length_mean,

        "Fwd Packet Length Std":
            fwd_length_std,

        "Bwd Packet Length Max":
            bwd_length_max,

        "Bwd Packet Length Min":
            bwd_length_min,

        "Bwd Packet Length Mean":
            bwd_length_mean,

        "Bwd Packet Length Std":
            bwd_length_std,

        "Flow Bytes/s":
            flow_bytes_per_second,

        "Flow Packets/s":
            flow_packets_per_second,

        "Flow IAT Mean":
            safe_mean(flow_iats_us),

        "Flow IAT Std":
            safe_std(flow_iats_us),

        "Flow IAT Max":
            safe_max(flow_iats_us),

        "Flow IAT Min":
            safe_min(flow_iats_us),

        "Fwd IAT Total":
            safe_sum(forward_iats_us),

        "Fwd IAT Mean":
            safe_mean(forward_iats_us),

        "Fwd IAT Std":
            safe_std(forward_iats_us),

        "Fwd IAT Max":
            safe_max(forward_iats_us),

        "Fwd IAT Min":
            safe_min(forward_iats_us),

        "Bwd IAT Total":
            safe_sum(backward_iats_us),

        "Bwd IAT Mean":
            safe_mean(backward_iats_us),

        "Bwd IAT Std":
            safe_std(backward_iats_us),

        "Bwd IAT Max":
            safe_max(backward_iats_us),

        "Bwd IAT Min":
            safe_min(backward_iats_us),

        "Fwd PSH Flags":
            flow.forward_psh_count,

        "Fwd URG Flags":
            flow.forward_urg_count,

        "Fwd Header Length":
            flow.forward_header_length,

        "Bwd Header Length":
            flow.backward_header_length,

        "Fwd Packets/s":
            forward_packets_per_second,

        "Bwd Packets/s":
            backward_packets_per_second,

        "Min Packet Length":
            packet_length_min,

        "Max Packet Length":
            packet_length_max,

        "Packet Length Mean":
            packet_length_mean,

        "Packet Length Std":
            packet_length_std,

        "Packet Length Variance":
            packet_length_variance,

        "FIN Flag Count":
            flow.fin_count,

        "SYN Flag Count":
            flow.syn_count,

        "RST Flag Count":
            flow.rst_count,

        "PSH Flag Count":
            flow.psh_count,

        "ACK Flag Count":
            flow.ack_count,

        "URG Flag Count":
            flow.urg_count,

        "CWE Flag Count":
            flow.cwr_count,

        "ECE Flag Count":
            flow.ece_count,

        "Down/Up Ratio":
            down_up_ratio,

        "Average Packet Size":
            average_packet_size,

        "Avg Fwd Segment Size":
            average_forward_segment_size,

        "Avg Bwd Segment Size":
            average_backward_segment_size,

        "Subflow Fwd Packets":
            subflow_forward_packets,

        "Subflow Fwd Bytes":
            subflow_forward_bytes,

        "Subflow Bwd Packets":
            subflow_backward_packets,

        "Subflow Bwd Bytes":
            subflow_backward_bytes,

        "Init_Win_bytes_forward":
            init_window_forward,

        "Init_Win_bytes_backward":
            init_window_backward,

        "act_data_pkt_fwd":
            flow.forward_data_packets,

        "min_seg_size_forward":
            min_forward_segment_size,

        "Active Mean":
            active_mean,

        "Active Std":
            active_std,

        "Active Max":
            active_max,

        "Active Min":
            active_min,

        "Idle Mean":
            idle_mean,

        "Idle Std":
            idle_std,

        "Idle Max":
            idle_max,

        "Idle Min":
            idle_min,
    }


    # -----------------------------------------
    # Schema validation
    # -----------------------------------------

    if list(features.keys()) != FEATURE_COLUMNS:

        raise RuntimeError(
            "Feature schema ordering mismatch."
        )


    if len(features) != 69:

        raise RuntimeError(
            f"Expected 69 features, got {len(features)}."
        )


    # -----------------------------------------
    # Value sanitization
    # -----------------------------------------

    sanitized_features = {

        column: sanitize_feature_value(
            features[column]
        )

        for column in FEATURE_COLUMNS
    }


    return sanitized_features


def extract_feature_vector(flow):

    features = extract_features(flow)


    vector = np.array(
        [
            features[column]
            for column in FEATURE_COLUMNS
        ],
        dtype=np.float64,
    )


    return vector.reshape(
        1,
        -1,
    )