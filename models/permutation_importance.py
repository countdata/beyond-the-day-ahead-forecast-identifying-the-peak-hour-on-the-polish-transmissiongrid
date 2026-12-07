from pathlib import Path

import numpy as np
import pandas as pd


# ===============================================================================================
# 1. Keep the existing source groups together when shuffling whole days
# ===============================================================================================


def featureGroups(names):

    groups = {}
    for position, name in enumerate(names):
        name = str(name)
        if name.startswith(("forecasted_load", "load_m_", "load_p_", "rank_load_forecast")):
            group = "tso_forecast"
        elif name.startswith(("actual_load_", "rank_load_prevDay")):
            group = "past_load"
        elif name.startswith(("temperature_c", "temp_m_", "temp_p_")):
            group = "temperature"
        else:
            group = name
        if group not in groups:
            groups[group] = []
        groups[group].append(position)

    groups["tso_forecast_past_load"] = groups["tso_forecast"] + groups["past_load"]
    return groups


# ===============================================================================================
# 2. Score each day with the same top-1 tie rule as the model search
# ===============================================================================================


def recallPerDay(scores, labels):

    if scores.shape != (len(labels), 24) or not np.isfinite(scores).all():
        raise ValueError("Expected 24 finite scores per day.")

    # Stable sorting puts the higher hour first when scores are equal, as in sklearn.
    ranked_hours = np.argsort(scores, axis=1, kind="stable")[:, ::-1]
    predicted_hour = ranked_hours[:, 0]
    recall_1 = (predicted_hour == labels).astype(int)
    recall_2 = (ranked_hours[:, :2] == labels[:, None]).any(axis=1).astype(int)
    return predicted_hour, recall_1, recall_2


# ===============================================================================================
# 3. Save every day's permuted scores before making the group averages
# ===============================================================================================


def savePermutationScores(predict_scores, inputs, labels, dates, names, folder, settings, n_repeats=30):
    """Validation uses the original model-seed-specific permutations."""
    folder = Path(folder)
    saved_scores = pd.read_csv(folder / "validation_scores.csv")
    return _savePermutationScores(
        predict_scores, inputs, labels, dates, names, folder, settings, n_repeats,
        saved_scores, "val", np.random.default_rng(settings["seed"]),
    )


def saveTestPermutationScores(predict_scores, inputs, labels, dates, names, folder, settings, n_repeats=30):
    """Score refit predictions on the ID year or omitted CS season in seasonal year 2023.

    Inputs are aligned by day. The refit's test_scores.csv uses the same long
    format as validation_scores.csv. Each refit has its own output folder.
    """
    folder = Path(folder)
    dates = pd.DatetimeIndex(dates)
    inputs = np.asarray(inputs)
    labels = np.asarray(labels)
    if inputs.shape != (len(dates), len(names), 24) or labels.shape != (len(dates),):
        raise ValueError("Expected one labelled 24-hour profile per test day.")

    seasons = ("winter", "spring", "summer", "autumn")
    boundaries = pd.date_range("2022-12-01", periods=5, freq="3MS")
    role = settings["role"]
    if role not in ("role_id", *("role_cs_" + season for season in seasons)):
        raise ValueError(f"Unknown test role: {role}")
    periods = dict(zip(seasons, zip(boundaries[:-1], boundaries[1:])))
    if role != "role_id":
        omitted_season = role.removeprefix("role_cs_")
        periods = {omitted_season: periods[omitted_season]}

    expected_days = pd.DatetimeIndex([
        day for start, stop in periods.values()
        for day in pd.date_range(start, stop, inclusive="left")
    ])
    if not dates.sort_values().equals(expected_days):
        raise ValueError(f"Test dates must match the eligible days for {role}.")
    saved = pd.read_csv(folder / "test_scores.csv", parse_dates=["local_date"])
    saved = saved.sort_values(["local_date", "hour"])
    np.testing.assert_array_equal(saved["local_date"], expected_days.repeat(24))
    np.testing.assert_array_equal(saved["hour"], np.tile(np.arange(24), len(dates)))

    summaries = []
    for season, (start, stop) in periods.items():
        days = pd.date_range(start, stop, inclusive="left")
        indices = dates.get_indexer(days)
        # The start date fixes the sequence independently of model, seed and role.
        permutation_seed = int(start.strftime("%Y%m%d"))
        metadata = dict(settings, test_season=season, permutation_seed=permutation_seed)
        destination = folder / "test_permutation" / season
        destination.mkdir(parents=True, exist_ok=True)
        summaries.append(_savePermutationScores(
            predict_scores, inputs[indices], labels[indices], days, names,
            destination, metadata, n_repeats, saved[saved["local_date"].isin(days)],
            "test", np.random.default_rng(permutation_seed),
        ))
    return pd.concat(summaries, ignore_index=True)


def _savePermutationScores(predict_scores, inputs, labels, dates, names, folder, settings,
                           n_repeats, saved_scores, evaluation_split, rng):

    folder = Path(folder)
    dates = pd.to_datetime(dates).to_numpy()
    labels = np.asarray(labels, dtype=int)
    if inputs.shape != (len(dates), len(names), 24) or len(labels) != len(dates):
        raise ValueError("Permutation inputs must contain complete, aligned days.")
    if len(np.unique(dates)) != len(dates) or n_repeats < 1:
        raise ValueError("Use unique dates and at least one permutation repeat.")

    groups = featureGroups(names)
    baseline = predict_scores(inputs)
    base_hour, base_recall_1, base_recall_2 = recallPerDay(baseline, labels)

    # Match unpermuted predictions to the saved scores for this split.
    np.testing.assert_array_equal(pd.to_datetime(saved_scores["local_date"].iloc[::24]), dates)
    np.testing.assert_array_equal(saved_scores["peak_hour"].iloc[::24], labels)
    np.testing.assert_allclose(
        baseline, saved_scores["score"].to_numpy().reshape(-1, 24), rtol=1e-5, atol=1e-6
    )

    daily_path = folder / "permutation_scores_per_day.tmp"
    first_write = True
    rows = []
    for repeat in range(1, n_repeats + 1):
        order = rng.permutation(len(dates))
        for group, columns in groups.items():
            permuted = inputs.copy()
            permuted[:, columns, :] = inputs[order][:, columns, :]
            scores = predict_scores(permuted)
            predicted_hour, recall_1, recall_2 = recallPerDay(scores, labels)

            daily = pd.DataFrame({
                "local_date": dates,
                "permuted_from_date": dates[order],
                "feature_group": group,
                "repeat": repeat,
                "peak_hour": labels,
                "base_predicted_hour": base_hour,
                "permuted_predicted_hour": predicted_hour,
                "base_recall_at_1": base_recall_1,
                "permuted_recall_at_1": recall_1,
                "drop_recall_at_1": base_recall_1 - recall_1,
                "base_recall_at_2": base_recall_2,
                "permuted_recall_at_2": recall_2,
                "drop_recall_at_2": base_recall_2 - recall_2,
            })
            for hour in range(24):
                daily[f"score_hour_{hour:02d}"] = scores[:, hour]
            for key, value in settings.items():
                daily[key] = value
            daily["evaluation_split"] = evaluation_split
            daily.to_csv(daily_path, mode="w" if first_write else "a", header=first_write, index=False)
            first_write = False

            row = dict(settings)
            row.update({
                "feature_group": group, "repeat": repeat,
                "evaluation_split": evaluation_split, "n_days": len(dates),
                "base_recall_at_1": base_recall_1.mean(),
                "permuted_recall_at_1": recall_1.mean(),
                "drop_recall_at_1": (base_recall_1 - recall_1).mean(),
                "base_recall_at_2": base_recall_2.mean(),
                "permuted_recall_at_2": recall_2.mean(),
                "drop_recall_at_2": (base_recall_2 - recall_2).mean(),
            })
            rows.append(row)
        print(f"Permutation importance: repeat {repeat}/{n_repeats} saved per day.", flush=True)

    daily_path.replace(folder / "permutation_scores_per_day.csv")
    repeats = pd.DataFrame(rows)
    repeats.to_csv(folder / "permutation_importance.csv", index=False)

    summary_rows = []
    for group, columns in groups.items():
        selected = repeats[repeats["feature_group"] == group]
        row = dict(settings)
        group_names = []
        for column in columns:
            group_names.append(str(names[column]))
        row.update({
            "feature_group": group, "features": "|".join(group_names),
            "evaluation_split": evaluation_split, "n_days": len(dates), "n_repeats": n_repeats,
        })
        for k in [1, 2]:
            values = selected[f"drop_recall_at_{k}"].to_numpy()
            row[f"drop_recall_at_{k}_mean"] = values.mean()
            row[f"drop_recall_at_{k}_std"] = values.std()
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(folder / "permutation_importance_summary.csv", index=False)
    return summary
