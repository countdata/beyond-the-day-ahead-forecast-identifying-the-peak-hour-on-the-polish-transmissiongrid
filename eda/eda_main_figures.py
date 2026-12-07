import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from paths import dataloader, setPlotStyle, styleAxes, saveFigure
from paths import colours, figure_width, contrastTextColour


# ===============================================================================================
# 1. Read the dataset from preprocess_02
# ===============================================================================================
# NOTE: The output of preprocess_02, after the imputation and the DST correction.
# NOTE: This script redraws the three EDA figures of the main text. The calculations are the
# same as in eda.py and eda_preprocessing_plots.py. Only the layout and the legends differ.


df = dataloader("dataset_thesis_polish_grid_preprocess_01.parquet")
df = df.copy()
# Sort by date and hour, so rank on first takes the earliest hour when loads are equal.
df = df.sort_values(["local_date", "hour"]).reset_index(drop=True)


# ===============================================================================================
# 2. Exclude the test year
# ===============================================================================================
# NOTE: Keep only the seasonal years 2016-2022. Test data may not shape any choice.


def subsetYears(df, year, test):
    df = df.copy()
    df = df.loc[df[year] != test]
    return df


df = subsetYears(df, "seasonal_year", 2023)
seasons = ["winter", "spring", "summer", "autumn"]


# ===============================================================================================
# 3. Figure settings
# ===============================================================================================
# NOTE: The colours, Garamond font, axes and save settings are loaded from paths.py.


setPlotStyle()


# ===============================================================================================
# 4. Peak hours by season and day type
# ===============================================================================================
# NOTE: Same figure as figure_2 in eda.py. The axis runs from 08:00 to 22:00, because no day
# peaked outside these hours. The legend is the standard legend, outside the plot area.


def plotPeakHourConcentration(df, col_date, col_load, col_season, col_daytype):

    df_tie = df.copy()

    # rank per day; a tie goes to the earliest hour, as in preprocess_03
    df_tie["rank_load"] = df_tie.groupby(col_date)[col_load].rank(
        method="first", ascending=False
    )
    # weekday is where dayofweek = [0,1,2,3,4] and weekend = [5,6]
    df_tie["day_type"] = np.where(df[col_daytype] <= 4, "weekday", "weekend")
    df_tie = df_tie.loc[df_tie["rank_load"] == 1.0]
    # Check that the shorter axis still shows every peak hour.
    assert df_tie["hour"].between(8, 22).all()
    shown_hours = pd.DataFrame({"hour": np.arange(8, 23, 1)})

    # One panel per season, with the same axes for comparison.
    fig, axs = plt.subplots(
        2, 2, figsize=(figure_width, 2.95), sharex=True, sharey=True
    )
    fig.subplots_adjust(
        left=0.11, right=0.985, bottom=0.275, top=0.936,
        wspace=0.08, hspace=0.39,
    )

    for i, season in enumerate(seasons):
        # only the peak hours of this season
        df_season = df_tie.loc[df_tie[col_season] == season]
        peakhour = df_season.groupby(["day_type"])["hour"].value_counts()
        peakhour = peakhour.reset_index(name="count")

        # create weekend distribution
        weekend = shown_hours.merge(
            peakhour[peakhour["day_type"] == "weekend"], on="hour", how="left"
        )
        weekend["count"] = weekend["count"].fillna(0)

        # create weekday distribution
        weekday = shown_hours.merge(
            peakhour[peakhour["day_type"] == "weekday"], on="hour", how="left"
        )
        weekday["count"] = weekday["count"].fillna(0)

        # Each day type has its own total number of days.
        weekday["share_pct"] = weekday["count"] / weekday["count"].sum() * 100
        weekend["share_pct"] = weekend["count"] / weekend["count"].sum() * 100
        # the bars per hour, 15 percentages per day type
        heights = {
            "Weekdays": weekday["share_pct"],
            "Weekends": weekend["share_pct"],
        }

        # draw in the panel of this season
        for day_number, (day_type, share) in enumerate(heights.items()):
            positions = shown_hours["hour"] + (day_number - 0.5) * 0.42
            axs.flat[i].bar(
                positions, share, width=0.42,
                color=colours[day_number], label=day_type,
            )

        axs.flat[i].set_title(season.title(), loc="left", pad=3)
        axs.flat[i].set_xlim(7.4, 22.6)
        axs.flat[i].set_ylim(0, 65)
        axs.flat[i].set_xticks([8, 10, 12, 14, 16, 18, 20, 22])
        axs.flat[i].set_yticks([0, 20, 40, 60])
        styleAxes(axs.flat[i])

    for ax in axs[:, 0]:
        ax.set_ylabel("Days (%)")
    for ax in axs[1]:
        ax.set_xlabel("Peak hour")

    # The standard legend with a frame, in one row below the panels and outside the plot area.
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", bbox_to_anchor=(0.5475, 0.01),
        ncol=2, frameon=True, handlelength=1.5, columnspacing=1.2,
    )

    return fig


fig = plotPeakHourConcentration(
    df, "local_date", "actual_load", "seasons", "day_of_week"
)
saveFigure(fig, "peak_hours")


# ===============================================================================================
# 5. Select complete days for the feature correlations
# ===============================================================================================
# NOTE: The output of preprocess_03, as in eda.py. The first 7 days have missing historical
# features, so the correlations use the same complete days for all features.


df_features = dataloader("dataset_thesis_polish_grid_preprocess_02.parquet")
df_features = df_features.copy()
df_features = df_features.sort_values(["local_date", "hour"]).reset_index(drop=True)
df_features = subsetYears(df_features, "seasonal_year", 2023)


def completeInputDays(df, col_date, columns):

    df = df.copy()
    # Check if all selected features are present at each hour.
    df["complete_inputs"] = df[columns].notna().all(axis=1)

    # Keep a day only when every hour passes this check.
    complete_days = df.groupby(col_date)["complete_inputs"].all()
    complete_dates = complete_days.loc[complete_days].index
    df_complete = df.loc[df[col_date].isin(complete_dates)].copy()

    return df_complete


correlation_columns = ["forecasted_load", "load_m_24"]
correlation_labels = ["Forecast D", "Forecast D−1"]

# Keep each column next to its shorter label for the plot.
for lag in range(2, 8):
    correlation_columns.append(f"actual_load_{lag}")
    correlation_labels.append(f"Load D−{lag}")

correlation_columns.extend(["temperature_c", "temp_m_24", "humidity"])
correlation_labels.extend(["Temp. D", "Temp. D−1", "Humidity D"])

hourly_features = completeInputDays(df_features, "local_date", correlation_columns)
print("Complete days:", hourly_features["local_date"].nunique())


# ===============================================================================================
# 6. Calculate and plot feature correlations
# ===============================================================================================
# NOTE: The standard correlation matrix: all features against all features, with the diagonal
# and a colour bar. The numbers are the same as in figure_B3.


# Calculate Spearman correlations on the same complete days for all features.
correlations = hourly_features[correlation_columns].corr(method="spearman")
correlation_values = correlations.loc[correlation_columns, correlation_columns].to_numpy()

correlation_colours = LinearSegmentedColormap.from_list(
    "correlations", [colours[2], "#FFFFFF", colours[0]]
)
feature_count = len(correlation_columns)

fig, ax = plt.subplots(figsize=(figure_width, 3.9))
fig.subplots_adjust(left=0.178, right=0.875, bottom=0.21, top=0.985)
heatmap = ax.imshow(
    correlation_values, cmap=correlation_colours, vmin=-1, vmax=1,
    aspect="auto", interpolation="nearest",
)
ax.set_xticks(
    range(feature_count), correlation_labels,
    rotation=45, ha="right", rotation_mode="anchor",
)
ax.set_yticks(range(feature_count), correlation_labels)
ax.tick_params(length=0)
for spine in ax.spines.values():
    spine.set_visible(False)

# Add the value to every cell, with white text on dark cells.
for row in range(feature_count):
    for column in range(feature_count):
        value = correlation_values[row, column]
        cell_colour = heatmap.cmap(heatmap.norm(value))
        label_colour = contrastTextColour(cell_colour)
        ax.text(
            column, row, f"{value:.2f}", ha="center", va="center",
            color=label_colour, fontsize=8,
        )

# The standard colour bar, to the right of the matrix.
colourbar = fig.colorbar(heatmap, ax=ax, fraction=0.046, pad=0.03)
colourbar.set_label("Spearman correlation")
colourbar.set_ticks([-1, -0.5, 0, 0.5, 1])
colourbar.outline.set_visible(False)
saveFigure(fig, "correlations")
