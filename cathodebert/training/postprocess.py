"""Tidy rules for CathodeBERT-Prop predictions.

The regression output has no lower bound, so a few predictions fall slightly below 0:
  - max_delta_volume, stability_charge, stability_discharge are non-negative by definition: values below 0 become 0;
  - average_voltage keeps its value (Materials Project labels include negative voltages);
  - specific energy = predicted voltage x formula capacity; None when the voltage is not above 0.
The same rules are used for test-set scores and candidate scoring.
"""

NONNEG = ('max_delta_volume', 'stability_charge', 'stability_discharge')   # target names


def tidy(target, value):
    """Tidied prediction: negative values of the non-negative targets become 0; average voltage is unchanged."""
    if value is None or target not in NONNEG:
        return value
    return value if value > 0 else 0.0


def energy(voltage, capacity):
    """Specific energy (Wh/kg) = voltage (V) x capacity (mAh/g); None if voltage <= 0 or a value is missing."""
    if voltage is None or capacity is None or voltage <= 0:
        return None
    return voltage * capacity
