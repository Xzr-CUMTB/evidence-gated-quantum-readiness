VALID_STATES = {"PASS", "FAIL", "NOT_REACHED", "NOT_ESTIMABLE"}


def compute_qrd(states):
    states = list(states)
    if len(states) != 7:
        raise ValueError("Exactly seven gate states are required")
    if any(state not in VALID_STATES for state in states):
        raise ValueError("Unknown gate state")
    if states[0] != "PASS":
        return -1
    deepest = -1
    for index, state in enumerate(states):
        if state != "PASS":
            break
        deepest = index
    return deepest


def validate_gate_row(row):
    states = [row[f"G{i}"] for i in range(7)]
    return compute_qrd(states) == int(row["QRD"])
