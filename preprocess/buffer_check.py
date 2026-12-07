import pandas as pd


# ===============================================================================================
# 1. Check the split boundary
# ===============================================================================================


def checkBuffer(frame, buffer_days=26):
    dates = pd.to_datetime(frame["local_date"])
    if not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError("Split dates must be unique and chronological.")
    counts = []
    for role in frame.columns:
        if not role.startswith("role_"):
            continue
        first_evaluation = dates[frame[role].isin(["val", "test"])].min()
        train_dates = dates[frame[role] == "train"]
        cutoff = first_evaluation - pd.Timedelta(days=buffer_days)
        if train_dates.empty or not (train_dates < cutoff).all():
            raise ValueError(f"{role} does not have a {buffer_days}-day buffer.")
        counts.append({
            "role": role,
            "train_days": int((frame[role] == "train").sum()),
            "val_days": int((frame[role] == "val").sum()),
            "test_days": int((frame[role] == "test").sum()),
            "last_train_day": str(train_dates.max().date()),
            "first_evaluation_day": str(first_evaluation.date()),
        })
    return counts
