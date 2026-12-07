import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from buffer_check import checkBuffer


# ===============================================================================================
# 1. Read data: split_tune, split_refit, deeplearning_windows, random_forest_data
# ===============================================================================================
project_path = Path(__file__).resolve().parents[1]
model_path = project_path / "data" / "models"


def readData(tune, refit, rf, dl):

    # file names for the parquet files
    parquet_filename = [tune, refit, rf]

    # name holders to store the df with their role.
    names = ["tune", "refit", "rf"]

    df = {}  # store the multple dfs in dict.
    for idx, name in enumerate(names):
        df[f"df_{name}"] = pd.read_parquet(
            model_path / parquet_filename[idx]
        )

        df[f"df_{name}"] = df[f"df_{name}"].reset_index(
            drop=True
        )  # reset index and drop the old index col.

    # access npz with np.load and unpack each array and save in seperate object
    with np.load(model_path / dl) as data:
        windows = data["windows"]
        channels = data["channels"]
        labels = data["labels"]
        dates = data["dates"]

    return (
        df["df_tune"],
        df["df_refit"],
        df["df_rf"],
        windows,
        labels,
        channels,
        dates,
    )


df_tune, df_refit, df_rf, windows, labels, channels, dates = readData(
    "dataset_thesis_polish_grid_split_tune_five_seeds.parquet",
    "dataset_thesis_polish_grid_split_refit_five_seeds.parquet",
    "random_forest_data.parquet",
    "deeplearning_windows.npz",
)
# Validate day order before applying positional masks to the windows.
window_dates = pd.to_datetime(dates).to_numpy()
for frame in [df_tune, df_refit]:
    checkBuffer(frame)
    np.testing.assert_array_equal(pd.to_datetime(frame["local_date"]), window_dates)
rf_dates = pd.to_datetime(df_rf["local_date"]).to_numpy().reshape(-1, 24)
np.testing.assert_array_equal(rf_dates[:, 0], window_dates)
if not (rf_dates == rf_dates[:, :1]).all():
    raise ValueError("The RF rows are not grouped into complete days.")
np.testing.assert_array_equal(
    df_rf["hour"].to_numpy().reshape(-1, 24),
    np.tile(np.arange(24), (len(dates), 1)),
)
rf_labels = (df_rf["rank_actual"].to_numpy().reshape(-1, 24) == 1)
if not (rf_labels.sum(axis=1) == 1).all():
    raise ValueError("Each day must have exactly one peak label.")
np.testing.assert_array_equal(rf_labels.argmax(axis=1), labels)

# ===============================================================================================
# 2. MinMax Normalization Scaling  of continuous features (InceptionTime & Transformer)
# ===============================================================================================


def minMaxFeatures(df_tune, df_refit, windows, channels, col_role):

    # categorical features will not be standardized.
    channels_mask = []
    for channel in channels:
        channels_mask.append(not channel.startswith(("is_weekend", "rank_load_")))
    channels_mask = np.array(channels_mask)  # is_weekend an rank_load_{c} are descrete feature. therefore, left out.

    # select the local_date and split to align with channels and dates.
    # subset train, val en test
    mask_train_tune = df_tune[col_role].to_numpy() == "train"
    mask_val_tune = df_tune[col_role].to_numpy() == "val"

    # reshape train to 2D array, as MinMax does not like 3D :D
    flat_train_tune = windows[
        mask_train_tune,
        :,
    ].reshape(-1, len(channels))

    # reshape val to 2D array, as MinMax does not like 3D :D
    flat_val_tune = windows[
        mask_val_tune,
        :,
    ].reshape(-1, len(channels))

    # fit on train without is_weekend, transform val and test with the train fit
    scaler_tune = MinMaxScaler()
    scaled_train_tune = scaler_tune.fit_transform(
        flat_train_tune[:, channels_mask]
    )  # if false (is_weekend) than it is not applicable.
    scaled_val_tune = scaler_tune.transform(flat_val_tune[:, channels_mask])
    # scaled_test_tune = scaler_tune.transform(flat_test_tune[:, channels_mask])

    # put the scaled columns back in the same columns, is_weekend stays as it was
    flat_train_tune[:, channels_mask] = scaled_train_tune
    flat_val_tune[:, channels_mask] = scaled_val_tune
    # flat_test_tune[:, channels_mask] = scaled_test_tune

    # rescale back to 3 dimensions
    days_train_tune = flat_train_tune.reshape(windows[mask_train_tune, :].shape)
    days_val_tune = flat_val_tune.reshape(windows[mask_val_tune, :].shape)
    # days_test_tune = flat_test_tune.reshape(windows[mask_test_tune, :].shape)

    # form one window again by using windows as placeholders for
    windows_scaled_tune = windows.copy()

    # takes the days where the mask is True, in date order. it overwrites the old (copy) windows with the new values.
    windows_scaled_tune[mask_train_tune] = days_train_tune
    windows_scaled_tune[mask_val_tune] = days_val_tune

    # part 2 refit
    # subset train en test
    mask_train_refit = df_refit[col_role].to_numpy() == "train"
    mask_test_refit = df_refit[col_role].to_numpy() == "test"

    # reshape train to 2D array, as MinMax does not like 3D :D
    flat_train_refit = windows[
        mask_train_refit,
        :,
    ].reshape(-1, len(channels))

    # reshape test to 2D array, as MinMax does not like 3D :D
    flat_test_refit = windows[
        mask_test_refit,
        :,
    ].reshape(-1, len(channels))

    # fit on train without is_weekend, transform test with the train fit
    scaler_refit = MinMaxScaler()
    scaled_train_refit = scaler_refit.fit_transform(flat_train_refit[:, channels_mask])
    scaled_test_refit = scaler_refit.transform(flat_test_refit[:, channels_mask])

    # put the scaled columns back in the same columns, is_weekend stays as it was
    flat_train_refit[:, channels_mask] = scaled_train_refit
    flat_test_refit[:, channels_mask] = scaled_test_refit

    # rescale back to 3 dimensions
    days_train_refit = flat_train_refit.reshape(windows[mask_train_refit, :].shape)
    days_test_refit = flat_test_refit.reshape(windows[mask_test_refit, :].shape)

    # form one window again by using windows as placeholders for
    windows_scaled_refit = windows.copy()

    # takes the days where the mask is True, in date order. it overwrites the old (copy) windows with the new values.
    windows_scaled_refit[mask_train_refit] = days_train_refit
    windows_scaled_refit[mask_test_refit] = days_test_refit

    return windows_scaled_tune, windows_scaled_refit


# Per model a seperate tune an refit window.
windows_minmax_tune_role_id, windows_minmax_refit_role_id = minMaxFeatures(
    df_tune, df_refit, windows, channels, "role_id"
)
windows_minmax_tune_role_cs_spring, windows_minmax_refit_role_cs_spring = (
    minMaxFeatures(df_tune, df_refit, windows, channels, "role_cs_spring")
)
windows_minmax_tune_role_cs_autumn, windows_minmax_refit_role_cs_autumn = (
    minMaxFeatures(df_tune, df_refit, windows, channels, "role_cs_autumn")
)
windows_minmax_tune_role_cs_summer, windows_minmax_refit_role_cs_summer = (
    minMaxFeatures(df_tune, df_refit, windows, channels, "role_cs_summer")
)
windows_minmax_tune_role_cs_winter, windows_minmax_refit_role_cs_winter = (
    minMaxFeatures(df_tune, df_refit, windows, channels, "role_cs_winter")
)

# ===============================================================================================
# 3. Standardize of continuous features (InceptionTime & Transformer)
# ===============================================================================================


def standardizeFeatures(df_tune, df_refit, windows, channels, col_role):

    # categorical features will not be standardized.
    channels_mask = []
    for channel in channels:
        channels_mask.append(not channel.startswith(("is_weekend", "rank_load_")))
    channels_mask = np.array(channels_mask)  # is_weekend an rank_load_{c} are descrete feature. therefore, left out.

    # select the local_date and split to align with channels and dates.
    # subset train, val en test
    mask_train_tune = df_tune[col_role].to_numpy() == "train"
    mask_val_tune = df_tune[col_role].to_numpy() == "val"

    # reshape train to 2D array, as StandardScaler does not like 3D :D
    flat_train_tune = windows[
        mask_train_tune,
        :,
    ].reshape(-1, len(channels))

    # reshape val to 2D array, as StandardScaler does not like 3D :D
    flat_val_tune = windows[
        mask_val_tune,
        :,
    ].reshape(-1, len(channels))

    # fit on train without is_weekend, transform val and test with the train fit
    scaler_tune = StandardScaler()
    scaled_train_tune = scaler_tune.fit_transform(
        flat_train_tune[:, channels_mask]
    )  # if false (is_weekend) than it is not applicable.
    scaled_val_tune = scaler_tune.transform(flat_val_tune[:, channels_mask])
    # scaled_test_tune = scaler_tune.transform(flat_test_tune[:, channels_mask])

    # put the scaled columns back in the same columns, is_weekend stays as it was
    flat_train_tune[:, channels_mask] = scaled_train_tune
    flat_val_tune[:, channels_mask] = scaled_val_tune
    # flat_test_tune[:, channels_mask] = scaled_test_tune

    # rescale back to 3 dimensions
    days_train_tune = flat_train_tune.reshape(windows[mask_train_tune, :].shape)
    days_val_tune = flat_val_tune.reshape(windows[mask_val_tune, :].shape)
    # days_test_tune = flat_test_tune.reshape(windows[mask_test_tune, :].shape)

    # form one window again by using windows as placeholders for
    windows_scaled_tune = windows.copy()

    # takes the days where the mask is True, in date order. it overwrites the old (copy) windows with the new values.
    windows_scaled_tune[mask_train_tune] = days_train_tune
    windows_scaled_tune[mask_val_tune] = days_val_tune

    # part 2 refit
    # subset train en test
    mask_train_refit = df_refit[col_role].to_numpy() == "train"
    mask_test_refit = df_refit[col_role].to_numpy() == "test"

    # reshape train to 2D array, as StandardScaler does not like 3D :D
    flat_train_refit = windows[
        mask_train_refit,
        :,
    ].reshape(-1, len(channels))

    # reshape test to 2D array, as StandardScaler does not like 3D :D
    flat_test_refit = windows[
        mask_test_refit,
        :,
    ].reshape(-1, len(channels))

    # fit on train without is_weekend, transform test with the train fit
    scaler_refit = StandardScaler()
    scaled_train_refit = scaler_refit.fit_transform(flat_train_refit[:, channels_mask])
    scaled_test_refit = scaler_refit.transform(flat_test_refit[:, channels_mask])

    # put the scaled columns back in the same columns, is_weekend stays as it was
    flat_train_refit[:, channels_mask] = scaled_train_refit
    flat_test_refit[:, channels_mask] = scaled_test_refit

    # rescale back to 3 dimensions
    days_train_refit = flat_train_refit.reshape(windows[mask_train_refit, :].shape)
    days_test_refit = flat_test_refit.reshape(windows[mask_test_refit, :].shape)

    # form one window again by using windows as placeholders for
    windows_scaled_refit = windows.copy()

    # takes the days where the mask is True, in date order. it overwrites the old (copy) windows with the new values.
    windows_scaled_refit[mask_train_refit] = days_train_refit
    windows_scaled_refit[mask_test_refit] = days_test_refit

    return windows_scaled_tune, windows_scaled_refit


# Per model a seperate tune an refit window.
windows_scaled_tune_role_id, windows_scaled_refit_role_id = standardizeFeatures(
    df_tune, df_refit, windows, channels, "role_id"
)
windows_scaled_tune_role_cs_spring, windows_scaled_refit_role_cs_spring = (
    standardizeFeatures(df_tune, df_refit, windows, channels, "role_cs_spring")
)
windows_scaled_tune_role_cs_autumn, windows_scaled_refit_role_cs_autumn = (
    standardizeFeatures(df_tune, df_refit, windows, channels, "role_cs_autumn")
)
windows_scaled_tune_role_cs_summer, windows_scaled_refit_role_cs_summer = (
    standardizeFeatures(df_tune, df_refit, windows, channels, "role_cs_summer")
)
windows_scaled_tune_role_cs_winter, windows_scaled_refit_role_cs_winter = (
    standardizeFeatures(df_tune, df_refit, windows, channels, "role_cs_winter")
)


# ===============================================================================================
# 4. perDayNormalisation: pre-process instance normalisation (SQ3)
# ===============================================================================================


def perDayNormalisation(windows, channels):

    # categorical features will not be standardized.
    channels_mask = []
    for channel in channels:
        channels_mask.append(not channel.startswith(("is_weekend", "rank_load_")))
    channels_mask = np.array(channels_mask)  # is_weekend an rank_load_{c} are descrete feature. therefore, left out.

    mean = np.mean(
        windows[:, :, channels_mask], axis=1, keepdims=True
    )  # shape is (2922,1,62)
    var = np.var(
        windows[:, :, channels_mask], axis=1, keepdims=True
    )  # shape is (2922,1,62)

    instance_norm = np.subtract(windows[:, :, channels_mask], mean) / np.sqrt(
        var
    )  # shape is (2922,24,62)

    window_in = windows.copy()
    window_in[:, :, channels_mask] = (
        instance_norm  # putting the instance normalised features back into windows :D
    )

    return window_in


windows_instance_normalisation = perDayNormalisation(windows, channels)

# ===============================================================================================
# 5. Non-scaled Features: a function that creates a copy of windows and save it as windows_raw
# ===============================================================================================


def nonScaledFeatures(windows):
    window_non_scaled = windows.copy()

    return window_non_scaled


windows_raw = nonScaledFeatures(windows)


# ===============================================================================================
# 6. Save data for each model
# ===============================================================================================
# NOTE: One dataset for InceptionTime and the Transformer, so both get exactly the same input (step 0, rule 4b).
#       The Random Forest reads random_forest_data.parquet and the split files, nothing changes for it here.
# NOTE: aeon and sktime both want (days, channels, hours). The windows are (days, hours, channels).


def saveModelData(folder, file_name, arrays):

    # the windows get swapped to (days, channels, hours), the other arrays stay as they are
    arrays_to_save = {}
    for name, array in arrays.items():
        if name.startswith("windows"):
            arrays_to_save[name] = np.transpose(array, (0, 2, 1))
        else:
            arrays_to_save[name] = array

    # every array is saved under its own name, so the model files can load it with data["name"]
    np.savez(Path(folder) / file_name, **arrays_to_save)

    return list(arrays_to_save.keys())


saved_names = saveModelData(
    model_path,
    "deeplearning_windows_models_five_seeds.npz",
    {
        # non-scaled features aka raw
        "windows_raw": windows_raw,
        # MinMax objects
        "windows_minmax_tune_role_id": windows_minmax_tune_role_id,
        "windows_minmax_refit_role_id": windows_minmax_refit_role_id,
        "windows_minmax_tune_role_cs_winter": windows_minmax_tune_role_cs_winter,
        "windows_minmax_refit_role_cs_winter": windows_minmax_refit_role_cs_winter,
        "windows_minmax_tune_role_cs_spring": windows_minmax_tune_role_cs_spring,
        "windows_minmax_refit_role_cs_spring": windows_minmax_refit_role_cs_spring,
        "windows_minmax_tune_role_cs_summer": windows_minmax_tune_role_cs_summer,
        "windows_minmax_refit_role_cs_summer": windows_minmax_refit_role_cs_summer,
        "windows_minmax_tune_role_cs_autumn": windows_minmax_tune_role_cs_autumn,
        "windows_minmax_refit_role_cs_autumn": windows_minmax_refit_role_cs_autumn,
        # StandardScaler objects
        "windows_scaled_tune_role_id": windows_scaled_tune_role_id,
        "windows_scaled_refit_role_id": windows_scaled_refit_role_id,
        "windows_scaled_tune_role_cs_winter": windows_scaled_tune_role_cs_winter,
        "windows_scaled_refit_role_cs_winter": windows_scaled_refit_role_cs_winter,
        "windows_scaled_tune_role_cs_spring": windows_scaled_tune_role_cs_spring,
        "windows_scaled_refit_role_cs_spring": windows_scaled_refit_role_cs_spring,
        "windows_scaled_tune_role_cs_summer": windows_scaled_tune_role_cs_summer,
        "windows_scaled_refit_role_cs_summer": windows_scaled_refit_role_cs_summer,
        "windows_scaled_tune_role_cs_autumn": windows_scaled_tune_role_cs_autumn,
        "windows_scaled_refit_role_cs_autumn": windows_scaled_refit_role_cs_autumn,
        # Instance normalisation objects
        "windows_instance_normalisation": windows_instance_normalisation,
        # the label, date en channel objects.
        "labels": labels,
        "dates": dates,
        "channels": channels,
    },
)


print("Prepared 26-day model inputs:", model_path)
