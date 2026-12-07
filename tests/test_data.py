import pandas as pd
import pytest
from src.data import patient_group_split


def test_patient_groups_never_cross_partitions():
    rows = []
    for patient in range(100):
        for encounter in range(2):
            rows.append({"patient_nbr": patient + 1, "readmitted_30d": (patient + encounter) % 2})
    frame = pd.DataFrame(rows)
    train, validation, test = patient_group_split(frame, random_state=7)
    groups = [set(part.patient_nbr) for part in (train, validation, test)]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
    assert len(train) + len(validation) + len(test) == len(frame)


def test_invalid_split_sizes_rejected():
    frame = pd.DataFrame({"patient_nbr": range(10), "readmitted_30d": [0, 1] * 5})
    with pytest.raises(ValueError):
        patient_group_split(frame, test_size=0.8, validation_size=0.3)
