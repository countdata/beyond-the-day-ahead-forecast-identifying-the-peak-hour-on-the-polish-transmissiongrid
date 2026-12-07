import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from paths import dataloader, setPlotStyle, styleAxes, addSeries, saveFigure
from paths import colours, purple, crimson, band_colour, figure_width, contrastTextColour
from scipy.stats import gaussian_kde, wasserstein_distance
from statsmodels.tsa.stattools import acf
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


# ===============================================================================================
# 1. Read the dataset from preprocess_02
# ===============================================================================================
# NOTE: The output of preprocess_02, after the imputation and the DST correction.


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
# NOTE: Fu et al. has weekendIdx as feature. Therefore, it is also interesting to check
# if the peak hour is still the same in the weekends.


def plotPeakHourConcentration(df, col_date, col_load, col_season, col_daytype):

    df_tie = df.copy()

    # rank per day; a tie goes to the earliest hour, as in preprocess_03
    df_tie["rank_load"] = df_tie.groupby(col_date)[col_load].rank(
        method="first", ascending=False
    )
    # weekday is where dayofweek = [0,1,2,3,4] and weekend = [5,6]
    df_tie["day_type"] = np.where(df[col_daytype] <= 4, "weekday", "weekend")
    df_tie = df_tie.loc[df_tie["rank_load"] == 1.0]
    # Keep all 24 hours in the plot, also hours that are never the peak hour.
    full_day = pd.DataFrame({"hour": np.arange(0, 24, 1)})

    # One panel per season, with the same axes for comparison.
    fig, axs = plt.subplots(
        2, 2, figsize=(figure_width, 3.35), sharex=True, sharey=True
    )
    fig.subplots_adjust(
        left=0.14, right=0.98, bottom=0.16, top=0.83,
        wspace=0.15, hspace=0.33,
    )
    peak_tables = []

    for i, season in enumerate(seasons):
        # only the peak hours of this season
        df_season = df_tie.loc[df_tie[col_season] == season]
        peakhour = df_season.groupby(["day_type"])["hour"].value_counts()
        peakhour = peakhour.reset_index(name="count")

        # create weekend distribution
        weekend = full_day.merge(
            peakhour[peakhour["day_type"] == "weekend"], on="hour", how="left"
        )
        weekend["count"] = weekend["count"].fillna(0)

        # create weekday distribution
        weekday = full_day.merge(
            peakhour[peakhour["day_type"] == "weekday"], on="hour", how="left"
        )
        weekday["count"] = weekday["count"].fillna(0)

        # Each day type has its own total number of days.
        weekday["share_pct"] = weekday["count"] / weekday["count"].sum() * 100
        weekend["share_pct"] = weekend["count"] / weekend["count"].sum() * 100
        # the bars per hour, 24 percentages per day type
        heights = {
            "Weekdays": weekday["share_pct"],
            "Weekends": weekend["share_pct"],
        }

        # draw in the panel of this season
        for day_number, (day_type, share) in enumerate(heights.items()):
            positions = full_day["hour"] + (day_number - 0.5) * 0.4
            axs.flat[i].bar(
                positions, share, width=0.38,
                color=colours[day_number], label=day_type,
            )

        # Keep the percentages in a table, next to the figure.
        peakhour[col_season] = season
        totals = peakhour.groupby("day_type")["count"].transform("sum")
        peakhour["share_pct"] = peakhour["count"] / totals * 100
        peak_tables.append(peakhour)

        axs.flat[i].set_title(season.title(), loc="left", pad=4)
        axs.flat[i].set_xlim(-0.8, 23.8)
        axs.flat[i].set_ylim(0, 65)
        axs.flat[i].set_xticks([0, 6, 12, 18, 23])
        axs.flat[i].set_yticks([0, 20, 40, 60])
        styleAxes(axs.flat[i])

    for ax in axs[:, 0]:
        ax.set_ylabel("Days (%)")
    for ax in axs[1]:
        ax.set_xlabel("Peak hour (local time)")

    # One legend above the four panels, so it does not cover the bars.
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.55, 0.99),
        ncol=2, frameon=False,
    )
    peak_daytype = pd.concat(peak_tables, ignore_index=True)

    return fig, peak_daytype


fig, peak_daytype = plotPeakHourConcentration(
    df, "local_date", "actual_load", "seasons", "day_of_week"
)
saveFigure(fig, "figure_2")


# ===============================================================================================
# 5. Compare peak-hour distributions for ID and CS
# ===============================================================================================
# NOTE: Use the peak hour from preprocess_03 and the training days from the tuning split.

df_features = dataloader("dataset_thesis_polish_grid_preprocess_02.parquet")
split = dataloader("dataset_thesis_polish_grid_split_tune_five_seeds.parquet")

day_ph_split = df_features.loc[df_features["rank_actual"] == 1, ["local_date", "hour"]]
day_ph_split = split.merge(day_ph_split, on="local_date", how="left", validate="one_to_one")


# ===============================================================================================
# statistic: Wasserstein distance between two sets of peak hours
# ===============================================================================================


def statistic(x, y):
    hours = np.arange(24)
    count_x = np.bincount(x.astype(int), minlength=24)
    count_y = np.bincount(y.astype(int), minlength=24)
    return wasserstein_distance(hours, hours, count_x, count_y)


# ===============================================================================================
# poolDistances: each season of 2022 against the ID and CS training pools
# ===============================================================================================
# NOTE: The ID pool is the same for all four seasons. The CS pool depends on the season left out.


def poolDistances(day_ph, col_hour, col_season, col_year, seasons, val_year):
    day_id = day_ph.loc[day_ph["role_id"] == "train"]

    rows = []
    for season in seasons:
        val = day_ph.loc[
            (day_ph[col_year] == val_year) & (day_ph[col_season] == season)
        ]
        pool_cs = day_ph.loc[day_ph["role_cs_" + season] == "train"]

        w_id = statistic(val[col_hour], day_id[col_hour])
        w_cs = statistic(val[col_hour], pool_cs[col_hour])

        rows.append([season, w_id, w_cs, w_cs - w_id])

    return pd.DataFrame(rows, columns=["season", "w_id", "w_cs", "difference"])


df_distances = poolDistances(
    day_ph_split,
    "hour",
    "seasons",
    "seasonal_year",
    seasons,
    2022,
)

print(df_distances.round(2).to_string(index=False))


# ===============================================================================================
# plotPoolDensities: peak-hour distributions of 2022 against the ID and CS training days
# ===============================================================================================
# NOTE: The Wasserstein distance is the mean number of hours the peak hours of one group
# must shift to match the other group. It is not the area between the two curves.
# NOTE: The curves are smoothed with a bandwidth of 0.9 hours, as in the scaling figures.


def plotPoolDensities(day_ph, df_distances, col_hour, col_season, col_year, val_year):

    day_ph = day_ph.copy()
    # the smooth curves are drawn on these hours
    hours = np.linspace(5, 24, 250)
    # the ID training days are the same for all four seasons
    pool_id = day_ph.loc[day_ph["role_id"] == "train"]

    # One column per season: ID in the top row and CS in the bottom row.
    fig, axs = plt.subplots(
        2, 4, figsize=(figure_width, 3.25), sharex=True, sharey=True
    )
    fig.subplots_adjust(
        left=0.10, right=0.985, bottom=0.31, top=0.84,
        wspace=0.10, hspace=1.10,
    )

    for i, season in enumerate(seasons):
        # the days of this season in 2022 and the CS training days without this season
        val = day_ph.loc[(day_ph[col_year] == val_year) & (day_ph[col_season] == season)]
        pool_cs = day_ph.loc[day_ph["role_cs_" + season] == "train"]

        # smooth distribution of the peak hours of each group
        curve_val = gaussian_kde(val[col_hour], bw_method=0.9 / val[col_hour].std())
        curve_id = gaussian_kde(pool_id[col_hour], bw_method=0.9 / pool_id[col_hour].std())
        curve_cs = gaussian_kde(pool_cs[col_hour], bw_method=0.9 / pool_cs[col_hour].std())

        # the two distances of this season, from poolDistances
        distance = df_distances.loc[df_distances["season"] == season]
        w_id = distance["w_id"].iloc[0]
        w_cs = distance["w_cs"].iloc[0]

        # top row: the ID training days and 2022, as in the scaling figures
        # Shade the smooth curves so there are no steps behind their peaks.
        axs[0, i].fill_between(hours, 0, curve_id(hours), color=colours[0], alpha=0.10)
        addSeries(axs[0, i], hours, curve_id(hours), 0, label="Training days")
        axs[0, i].fill_between(hours, 0, curve_val(hours), color=colours[1], alpha=0.10)
        addSeries(axs[0, i], hours, curve_val(hours), 1, label=str(val_year))
        axs[0, i].set_title(f"{season.capitalize()}: {w_id:.2f} h", loc="left", pad=4)

        # bottom row: the same 2022 curve, with the CS training days
        axs[1, i].fill_between(hours, 0, curve_cs(hours), color=colours[0], alpha=0.10)
        addSeries(axs[1, i], hours, curve_cs(hours), 0)
        axs[1, i].fill_between(hours, 0, curve_val(hours), color=colours[1], alpha=0.10)
        addSeries(axs[1, i], hours, curve_val(hours), 1)
        axs[1, i].set_title(f"{season.capitalize()}: {w_cs:.2f} h", loc="left", pad=4)

    for ax in axs.flat:
        ax.set_xlim(6, 24)
        ax.set_ylim(0, 0.30)
        ax.set_xticks([10, 15, 20])
        ax.set_yticks([0, 0.1, 0.2])
        styleAxes(ax)
        # no horizontal lines behind the curves
        ax.grid(False)

    for ax in axs[:, 0]:
        ax.set_ylabel("Density")

    # a heading above each row of panels
    fig.text(0.10, 0.935, "ID: training includes the season", fontweight="bold")
    fig.text(0.10, 0.578, "CS: training excludes the season", fontweight="bold")
    fig.supxlabel(
        "Peak hour (local time)", x=0.5425, y=0.16, fontsize=plt.rcParams["axes.labelsize"]
    )

    # The standard legend with a frame, in one row below the panels.
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", bbox_to_anchor=(0.5425, 0.0),
        ncol=2, frameon=True, handlelength=1.5, columnspacing=1.2,
    )

    return fig


fig = plotPoolDensities(
    day_ph_split, df_distances, "hour", "seasons", "seasonal_year", 2022
)
saveFigure(fig, "wasserstein_id_cs")


# ===============================================================================================
# 6. Calculate the mean hourly and weekday load
# ===============================================================================================
# NOTE: Hourly means use all days of each season. Weekday means use one daily mean per day.


def meanHourlyProfiles(df):

    # Mean load at each hour, separately for the four seasons.
    hourly_profiles = df.groupby(["seasons", "hour"]).agg(
        mean_load_mw=("actual_load", "mean"),
        n_days=("actual_load", "size"),
    ).reset_index()
    # Convert MW to GW for the axis labels.
    hourly_profiles["mean_load_gw"] = hourly_profiles["mean_load_mw"] / 1000

    return hourly_profiles


hourly_profiles = meanHourlyProfiles(df)

# First take one mean load per day, before comparing weekdays.
daily_load = df.groupby("local_date").agg(
    seasons=("seasons", "first"),
    day_of_week=("day_of_week", "first"),
    mean_load_mw=("actual_load", "mean"),
).reset_index()


def meanWeekdayLoad(daily_load):

    # Mean of the daily values per weekday and season.
    weekday_load = daily_load.groupby(["seasons", "day_of_week"]).agg(
        mean_load_mw=("mean_load_mw", "mean"),
        n_days=("mean_load_mw", "size"),
    ).reset_index()
    weekday_load["mean_load_gw"] = weekday_load["mean_load_mw"] / 1000

    return weekday_load


weekday_load = meanWeekdayLoad(daily_load)


# ===============================================================================================
# 7. Plot the mean load profiles
# ===============================================================================================


def plotHourlyProfiles(hourly_profiles, ax):

    for index, (season, color) in enumerate(zip(seasons, colours)):
        # Draw the hours in order, with the same colour for this season in both figures.
        selected = hourly_profiles.loc[hourly_profiles["seasons"].eq(season)]
        selected = selected.sort_values("hour")
        # Solid lines only; the colour separates the seasons.
        ax.plot(
            selected["hour"], selected["mean_load_gw"],
            color=color, linewidth=1.5, label=season.capitalize(),
        )

        # Mark the highest point of the mean profile.
        peak_index = selected["mean_load_gw"].idxmax()
        ax.scatter(
            selected.loc[peak_index, "hour"], selected.loc[peak_index, "mean_load_gw"],
            color=color, s=15, edgecolors=purple, linewidths=0.8, zorder=5,
        )

    ax.set_xlim(0, 23)
    ax.set_xticks([0, 6, 12, 18, 23])
    ax.set_xlabel("Hour (local time)")
    ax.set_ylabel("Actual load (GW)")
    styleAxes(ax)

    return ax


# The hourly profiles are the figure of the main text.
fig, ax = plt.subplots(figsize=(figure_width, 2.4))
fig.subplots_adjust(left=0.12, right=0.97, bottom=0.39, top=0.965)
hourly_axis = plotHourlyProfiles(hourly_profiles, ax)
# The standard legend with a frame, in one row below the panel and outside the plot area.
fig.legend(
    loc="lower center", bbox_to_anchor=(0.545, 0.01),
    ncol=4, frameon=True, handlelength=1.5, columnspacing=1.2,
)
saveFigure(fig, "figure_3")


def plotWeekdayLoad(weekday_load, ax):

    for index, season in enumerate(seasons):
        # Keep Monday to Sunday in calendar order.
        selected = weekday_load.loc[weekday_load["seasons"].eq(season)]
        selected = selected.sort_values("day_of_week")
        # Solid lines only; the colour separates the seasons.
        ax.plot(
            selected["day_of_week"], selected["mean_load_gw"],
            color=colours[index], linewidth=1.5, label=season.capitalize(),
        )

    weekday_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    ax.set_xticks(range(7), weekday_names)
    ax.set_xlabel("Weekday")
    ax.set_ylabel("Actual load (GW)")
    styleAxes(ax)

    return ax


# The weekday means are a separate figure for Appendix B.
fig, ax = plt.subplots(figsize=(figure_width, 2.75))
fig.subplots_adjust(left=0.12, right=0.97, bottom=0.34, top=0.97)
weekday_axis = plotWeekdayLoad(weekday_load, ax)
fig.legend(
    loc="lower center", bbox_to_anchor=(0.545, 0.01),
    ncol=4, frameon=True, handlelength=1.5, columnspacing=1.2,
)
saveFigure(fig, "figure_B5")


# ===============================================================================================
# 8. Calculate humidity for the training years
# ===============================================================================================
# NOTE: Step 3 uses the seasonal years 2016-2021 only, so days that may later serve for
# validation or testing do not decide the buffer. Humidity uses the calculation from preprocess_03.


# Validation and test years do not determine the dependence buffer.
df_train = subsetYears(df, "seasonal_year", 2022)


def humBosen(df, col_temp, col_dew):
    # Same humidity calculation as preprocess_03, using temperature and dewpoint in Celsius.
    numerator_dew = 17.625 * np.array(df[col_dew])
    denominator_dew = 243.04 + np.array(df[col_dew])
    numerator_temp = 17.625 * np.array(df[col_temp])
    denominator_temp = 243.04 + np.array(df[col_temp])
    df["humidity"] = (
        np.exp((numerator_dew / denominator_dew) - (numerator_temp / denominator_temp))
        * 100
    )

    return df


df_train = humBosen(df_train, "temperature_c", "dewpoint_c")


# ===============================================================================================
# 9. Remove calendar means
# ===============================================================================================
# NOTE: Subtract the season pattern before reading the dependence between days.
# The same correction is applied separately to actual load, the forecast and both weather variables.


def deseasonaliseLoad(df, col_load, cols_group):
    df = df.copy()

    df["mean_actual_load"] = df.groupby(cols_group)[col_load].transform(
        "mean"
    )  # mean per seasonal year, season, weekday and hour.
    # Subtract the mean of the matching calendar group from each hourly value.
    df["actual_load_corrected"] = df[col_load] - df["mean_actual_load"]

    return df


group_columns = ["seasonal_year", "seasons", "day_of_week", "hour"]
df_corrected = deseasonaliseLoad(df_train, "actual_load", group_columns)


# ===============================================================================================
# 10. Calculate daily autocorrelation
# ===============================================================================================
# NOTE: Take the daily mean of the corrected values, compute its ACF and the band of
# +-1.96/sqrt(n) (Hyndman & Athanasopoulos, 2021, section 2.9). The ACF length is the first
# positive lag inside the band. preprocess_04 builds the buffer; this EDA does not change the split.
# NOTE: n = 2,192 days, with a band of about 0.042. Later lags can leave the band again.


def dailyAcfLength(df, col_date, col_corrected, n_lags):
    df = df.copy()

    # step 1: take the daily mean of the corrected values, then calculate the ACF
    df_daily = (
        df.groupby(col_date)[col_corrected]
        .agg("mean")
        .reset_index(name="actual_load_corrected_mean")
    )
    acf_day = acf(df_daily["actual_load_corrected_mean"], nlags=n_lags)

    # step 2: compute 95%-band
    n = len(df_daily)
    band = 1.96 / np.sqrt(n)
    lags = np.arange(n_lags + 1)
    df_acf = pd.DataFrame({"lag": lags, "acf": acf_day, "band": band})

    # step 3: determine acf length, starting at the first positive lag
    inside_band = (df_acf["lag"] > 0) & (df_acf["acf"].abs() < df_acf["band"])
    candidates = df_acf.loc[inside_band, "lag"]
    if candidates.empty:
        # No crossing within the number of lags checked.
        acf_length = None
        df_out_of_band_after = df_acf.iloc[0:0].copy()
    else:
        acf_length = int(candidates.iloc[0])

        # step 4: next values after the first crossing that get out of the band
        df_acf_after = df_acf.loc[df_acf["lag"] > acf_length]
        mask_out_of_band = df_acf_after["acf"].abs() > df_acf_after["band"]
        df_out_of_band_after = df_acf_after.loc[mask_out_of_band]

    return acf_length, df_acf, df_out_of_band_after, df_daily


acf_length, df_acf, df_out_of_band_after, df_daily = dailyAcfLength(
    df_corrected, "local_date", "actual_load_corrected", 60
)

acf_columns = ["actual_load", "forecasted_load", "temperature_c", "humidity"]
acf_titles = ["Actual load", "Day-ahead load forecast", "Temperature", "Relative humidity"]
acf_tables = []
crossing_rows = []

for column in acf_columns:
    # Repeat the same calendar correction and daily ACF for each variable.
    df_corrected = deseasonaliseLoad(df_train, column, group_columns)
    # 400 lags cover more than one year, so the return of the dependence after a year is visible.
    acf_length, df_acf, df_out_of_band_after, df_daily = dailyAcfLength(
        df_corrected, "local_date", "actual_load_corrected", 400
    )
    # Keep the ACF values and first crossing together with the variable name.
    df_acf = df_acf.rename(columns={"lag": "lag_days"})
    df_acf["variable"] = column
    df_acf["band_lower"] = -df_acf["band"]
    df_acf["band_upper"] = df_acf["band"]
    acf_tables.append(df_acf)
    crossing_rows.append({
        "variable": column, "first_lag_days_within_band": acf_length
    })

daily_acf = pd.concat(acf_tables, ignore_index=True)
first_lags = pd.DataFrame(crossing_rows)
print(first_lags)


# ===============================================================================================
# 11. Plot daily autocorrelation
# ===============================================================================================
# NOTE: The daily ACF with its 95% band. The vertical line marks the first lag inside the band.
# Lag 0 is always 1 and is left out. The x-axis is marked per quarter of a year.


def plotDailyAcf(acf_table, crossings, variables, titles, n_lags):

    # One panel per variable, below each other with the same lag axis.
    fig, axes = plt.subplots(4, 1, figsize=(figure_width, 6.2), sharex=True, sharey=True)
    fig.subplots_adjust(
        left=0.12, right=0.985, bottom=0.15, top=0.965, hspace=0.38
    )

    for ax, column, title in zip(axes.flat, variables, titles):
        # Select the ACF and first crossing for this panel.
        values = acf_table.loc[acf_table["variable"] == column]
        values = values.loc[values["lag_days"] > 0].sort_values("lag_days")
        first_lag = crossings.loc[
            crossings["variable"] == column, "first_lag_days_within_band"
        ].iloc[0]
        lower_band = values["band_lower"].iloc[0]
        upper_band = values["band_upper"].iloc[0]

        # Draw one stem and dot for each lag over the reference band.
        ax.axhspan(lower_band, upper_band, color=band_colour, linewidth=0)
        ax.axhline(0, color=colours[0], linewidth=0.6)
        ax.vlines(values["lag_days"], 0, values["acf"], color=colours[0], linewidth=0.4)
        ax.plot(values["lag_days"], values["acf"], "o", color=colours[0], markersize=1.1, markeredgewidth=0)
        # Mark only the first positive lag inside the band.
        if pd.notna(first_lag):
            ax.axvline(first_lag, color=crimson, linewidth=1.1)
        ax.set_title(title, loc="left", pad=3)
        ax.set_xlim(0, n_lags + 1)
        ax.set_ylim(-0.5, 0.95)
        ax.set_xticks([1, 91, 182, 273, 365])
        ax.set_yticks([-0.3, 0, 0.3, 0.6, 0.9])
        ax.set_ylabel("Autocorrelation")
        styleAxes(ax)

    axes[-1].set_xlabel("Lag (days)")

    # The standard legend with a frame, in one row below the panels.
    legend_handles = [
        Line2D([], [], color=colours[0], marker="o", linestyle="none", label="Daily ACF"),
        Patch(facecolor=band_colour, label="95% reference band"),
        Line2D([], [], color=crimson, label="First lag in band"),
    ]
    fig.legend(
        handles=legend_handles, loc="lower center", bbox_to_anchor=(0.55, 0.01),
        ncol=3, frameon=True, handlelength=1.5, columnspacing=1.2,
    )

    return fig


fig = plotDailyAcf(daily_acf, first_lags, acf_columns, acf_titles, 400)
saveFigure(fig, "figure_4")


# ===============================================================================================
# 12. Find the peak hour and mean temperature of each day
# ===============================================================================================


def peakHourTable(df, date, actual, rank):
    df = df.copy()

    # Rank per day; equal loads are ordered by their first occurrence.
    df["rank_actual"] = df.groupby([date])[actual].rank(
        method="first", ascending=False
    )  # ascending=False gives the highest load rank 1.

    # subset rank 1, that is peakhour
    peak_hour = df[df["rank_actual"] == rank]

    # return the local date per peak hour and its season and year.
    peak_hour = peak_hour[[date, "hour", "seasons", "seasonal_year"]]

    return peak_hour.sort_values(by=date).reset_index(drop=True)


day_ph = peakHourTable(df, "local_date", "actual_load", 1.0)
day_ph = day_ph.rename(columns={"hour": "peak_hour"})
# Join the peak hour to the mean temperature of the same day.
daily_temperature = df.groupby("local_date")["temperature_c"].mean()
daily_temperature = daily_temperature.reset_index(name="temperature")
daily = day_ph.merge(daily_temperature, on="local_date", validate="one_to_one")


# ===============================================================================================
# 13. Group cold, middle and warm days within each season
# ===============================================================================================
# NOTE: Compare temperature groups within the same season. Cold is below P10 and warm is above P90;
# the thresholds use the daily mean temperature in 2016-2022.


def temperatureGroups(daily, col_season, col_temperature):

    daily = daily.copy()
    # Calculate P10 and P90 separately per season.
    thresholds = daily.groupby(col_season)[col_temperature].quantile([0.1, 0.9])
    thresholds = thresholds.unstack()
    thresholds = thresholds.rename(columns={0.1: "p10_c", 0.9: "p90_c"}).reset_index()
    # Give each day the two thresholds of its season.
    daily = daily.merge(thresholds, on=col_season, how="left", validate="many_to_one")

    # Days equal to either threshold stay in the middle group.
    daily["temperature_group"] = "Middle"
    daily.loc[daily[col_temperature] < daily["p10_c"], "temperature_group"] = "Cold"
    daily.loc[daily[col_temperature] > daily["p90_c"], "temperature_group"] = "Warm"

    return daily, thresholds


daily, thresholds = temperatureGroups(daily, "seasons", "temperature")


# ===============================================================================================
# 14. Count peak hours within the temperature groups
# ===============================================================================================


def peakHourShare(peak_hour_actual, col_group, col_hour):

    # Count how often each hour is the peak hour within a group.
    peak_hour_share = peak_hour_actual.groupby(col_group)[col_hour].value_counts()
    peak_hour_share = peak_hour_share.reset_index(name="count")

    # Each group has its own total number of days.
    group_total = peak_hour_share.groupby(col_group)["count"].transform("sum")

    # Express the count as a percentage of the days in that group.
    peak_hour_share["share_pct"] = peak_hour_share["count"] / group_total * 100
    peak_hour_share = peak_hour_share.sort_values(col_group + [col_hour])

    return peak_hour_share.reset_index(drop=True)


temperature_peaks = peakHourShare(
    daily, ["seasons", "temperature_group"], "peak_hour"
)
# Count the days per group for the labels next to the heatmap.
temperature_summary = daily.groupby(["seasons", "temperature_group"]).size()
temperature_summary = temperature_summary.reset_index(name="n_days")


# ===============================================================================================
# 15. Plot peak hours by temperature group
# ===============================================================================================


temperature_groups = ["Cold", "Middle", "Warm"]
frequency_colours = LinearSegmentedColormap.from_list(
    "frequency", ["#FFFFFF", band_colour, colours[0]]
)

# The season name stands to the left of its three rows, so the panels need no titles.
fig, axes = plt.subplots(4, 1, figsize=(figure_width, 3.0), sharex=True)
fig.subplots_adjust(
    left=0.42, right=0.86, bottom=0.15, top=0.96,
    hspace=0.17,
)

for ax, season in zip(axes.flat, seasons):
    season_peaks = temperature_peaks.loc[temperature_peaks["seasons"] == season]
    # Rows are temperature groups, columns are peak hours.
    peak_matrix = season_peaks.pivot(
        index="temperature_group", columns="peak_hour", values="share_pct"
    )
    # Use the same hours and group order in every season; absent peak hours get zero.
    peak_matrix = peak_matrix.reindex(
        index=temperature_groups, columns=range(8, 23)
    ).fillna(0)
    # Check that the displayed hours still contain all peak hours of each group.
    assert np.allclose(peak_matrix.sum(axis=1), 100)

    # Use the same colour scale for the four seasons.
    heatmap = ax.imshow(
        peak_matrix, cmap=frequency_colours, vmin=0, vmax=60,
        aspect="auto", interpolation="nearest",
    )

    # Show the temperature window of each group; P10 and P90 differ per season.
    season_thresholds = thresholds.loc[thresholds["seasons"] == season].iloc[0]
    p10 = f"{season_thresholds['p10_c']:.1f}".replace("-", "−")
    p90 = f"{season_thresholds['p90_c']:.1f}".replace("-", "−")
    group_labels = [
        f"Cold (< {p10} °C)", f"Middle ({p10} to {p90} °C)", f"Warm (> {p90} °C)"
    ]
    for row, group in enumerate(temperature_groups):

        # Label cells containing at least 10% of the group's days.
        for column, value in enumerate(peak_matrix.iloc[row]):
            if value >= 10:
                cell_colour = heatmap.cmap(heatmap.norm(value))
                label_colour = contrastTextColour(cell_colour)
                ax.text(
                    column, row, f"{value:.0f}", ha="center", va="center",
                    fontweight="bold", color=label_colour, fontsize=8,
                )

    ax.set_yticks(range(3), group_labels)
    ax.set_xticks(range(0, 15, 2), range(8, 23, 2))
    ax.tick_params(length=0)
    ax.set_ylabel(season.title(), rotation=0, ha="left", va="center", fontweight="bold")
    ax.yaxis.set_label_coords(-0.94, 0.5)
    for spine in ax.spines.values():
        spine.set_visible(False)

axes[-1].set_xlabel("Peak hour (local time)")

# One colourbar for all four panels.
colourbar_axis = fig.add_axes([0.89, fig.subplotpars.bottom, 0.022,
                             fig.subplotpars.top - fig.subplotpars.bottom])
colourbar = fig.colorbar(heatmap, cax=colourbar_axis)
colourbar.set_label("Days (%)")
colourbar.set_ticks([0, 20, 40, 60])
colourbar.outline.set_visible(False)
saveFigure(fig, "figure_5")
