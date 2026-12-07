import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
from paths import dataloader, setPlotStyle, styleAxes, addSeries, saveFigure
from paths import colours, figure_width, contrastTextColour
from scipy.stats import gaussian_kde
from sklearn.preprocessing import MinMaxScaler, StandardScaler


# ===============================================================================================
# 1. Read the features from preprocess_03
# ===============================================================================================
# NOTE: The output of preprocess_03, as in eda.py.
# It holds the cleaned data of preprocess_02 and the engineered features.


df = dataloader("dataset_thesis_polish_grid_preprocess_02.parquet")
df = df.copy()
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


# ===============================================================================================
# 3. Select complete days for the feature comparison
# ===============================================================================================
# NOTE: The first 7 days have missing historical features. Use the same complete days for
# all continuous features, so the distributions and correlations describe the same observations.


def completeInputDays(df, col_date, columns):

    df = df.copy()
    # Check if all selected features are present at each hour.
    df["complete_inputs"] = df[columns].notna().all(axis=1)

    # Keep a day only when every hour passes this check.
    complete_days = df.groupby(col_date)["complete_inputs"].all()
    complete_dates = complete_days.loc[complete_days].index
    df_complete = df.loc[df[col_date].isin(complete_dates)].copy()

    return df_complete


continuous_columns = ["forecasted_load", "load_m_24"]
# Add actual load at the same hour, 2 to 7 days back.
for lag in range(2, 8):
    continuous_columns.append(f"actual_load_{lag}")
continuous_columns.extend(["temperature_c", "humidity", "temp_m_24"])

hourly_features = completeInputDays(df, "local_date", continuous_columns)
print("Complete days:", hourly_features["local_date"].nunique())
seasons = ["winter", "spring", "summer", "autumn"]


# ===============================================================================================
# 4. Figure settings
# ===============================================================================================
# NOTE: The colours, Garamond font, axes and save settings are loaded from paths.py.


setPlotStyle()


# ===============================================================================================
# 5. Plot feature distributions by season
# ===============================================================================================
# NOTE: Compare the level and spread per season. The boxes contain all 24 hours of each day.


feature_columns = ["forecasted_load", "actual_load_2", "temperature_c", "humidity"]
feature_titles = [
    "Forecast load D", "Actual load D−2", "Temperature D", "Relative humidity D"
]
feature_units = ["GW", "GW", "°C", "%"]

# Use an existing axis, so the four features fit in one figure.


def boxPlotsSeason(df, col1, col2, ax):

    # Hourly values per season, always in the same order.
    data = (
        df[df[col1] == "winter"][col2],
        df[df[col1] == "spring"][col2],
        df[df[col1] == "summer"][col2],
        df[df[col1] == "autumn"][col2].dropna(),
    )
    # Hide outlier markers to keep the boxes readable; the values remain in the calculation.
    boxes = ax.boxplot(
        data, patch_artist=True, showfliers=False, widths=0.55,
        medianprops={"linewidth": 1.1},
        whiskerprops={"color": colours[0], "linewidth": 0.7},
        capprops={"color": colours[0], "linewidth": 0.7},
    )
    # Same colour per season, with a visible median on both light and dark boxes.
    for index, box in enumerate(boxes["boxes"]):
        box.set(facecolor=colours[index], edgecolor=colours[0], linewidth=0.7)
        median_colour = contrastTextColour(colours[index])
        boxes["medians"][index].set_color(median_colour)

    ax.set_xticks(range(1, 5), ["Win.", "Spr.", "Sum.", "Aut."])
    styleAxes(ax)

    return boxes


fig, axes = plt.subplots(2, 2, figsize=(figure_width, 3.2))
fig.subplots_adjust(
    left=0.11, right=0.98, bottom=0.10, top=0.91,
    wspace=0.36, hspace=0.55,
)
for index, column in enumerate(feature_columns):
    df_boxplot = hourly_features[["seasons", column]].copy()
    # Convert only the load features from MW to GW.
    if column in ["forecasted_load", "actual_load_2"]:
        df_boxplot[column] = df_boxplot[column] / 1000

    # Draw one feature per panel, with its unit on the y-axis.
    ax = axes.flat[index]
    boxes = boxPlotsSeason(df_boxplot, "seasons", column, ax)
    ax.set_title(feature_titles[index], loc="left", pad=4)
    ax.set_ylabel(feature_units[index])

saveFigure(fig, "figure_B1")

# Temperature alone is the figure of the main text; the seasons differ most in this feature.
fig, ax = plt.subplots(figsize=(figure_width, 2.3))
fig.subplots_adjust(left=0.12, right=0.97, bottom=0.13, top=0.96)
boxes = boxPlotsSeason(hourly_features, "seasons", "temperature_c", ax)
# One panel has room for the full season names.
ax.set_xticks(range(1, 5), ["Winter", "Spring", "Summer", "Autumn"])
ax.set_ylabel("Temperature (°C)")
# Panel A of the temperature figure; panel B is figure_5 from eda.py.
fig.text(0.01, 0.99, "A", fontweight="bold", va="top")
saveFigure(fig, "temperature_seasons")


# ===============================================================================================
# 6. Calculate and plot feature correlations
# ===============================================================================================


correlation_columns = ["forecasted_load", "load_m_24"]
correlation_labels = ["Forecast D", "Forecast D−1"]

# Keep each column next to its shorter label for the plot.
for lag in range(2, 8):
    correlation_columns.append(f"actual_load_{lag}")
    correlation_labels.append(f"Load D−{lag}")

correlation_columns.extend(["temperature_c", "temp_m_24", "humidity"])
correlation_labels.extend(["Temp. D", "Temp. D−1", "Humidity D"])
# Calculate Spearman correlations on the same complete days for all features.
correlations = hourly_features[correlation_columns].corr(method="spearman")
correlation_values = correlations.loc[correlation_columns, correlation_columns].to_numpy()

# Hide the repeated upper half of the symmetric matrix.
upper_triangle = np.triu(np.ones_like(correlation_values, dtype=bool), 1)
masked_values = np.ma.masked_where(upper_triangle, correlation_values)
correlation_colours = LinearSegmentedColormap.from_list(
    "correlations", [colours[2], "#FFFFFF", colours[0]]
)
correlation_colours.set_bad("white")
feature_count = len(correlation_columns)

# Use flat cells, so the matrix takes less height on the page.
fig, ax = plt.subplots(figsize=(figure_width, 3.4))
fig.subplots_adjust(left=0.178, right=0.985, bottom=0.235, top=0.985)
heatmap = ax.imshow(
    masked_values, cmap=correlation_colours, vmin=-1, vmax=1,
    aspect="auto", interpolation="nearest",
)
ax.set_xticks(
    range(feature_count), correlation_labels,
    rotation=55, ha="right", rotation_mode="anchor",
)
ax.set_yticks(range(feature_count), correlation_labels)
ax.tick_params(length=0)
for spine in ax.spines.values():
    spine.set_visible(False)

# Add the values only to the visible half, with white text on dark cells.
for row in range(feature_count):
    for column in range(row + 1):
        value = correlation_values[row, column]
        cell_colour = heatmap.cmap(heatmap.norm(value))
        label_colour = contrastTextColour(cell_colour)
        ax.text(
            column, row, f"{value:.2f}", ha="center", va="center",
            color=label_colour,
        )

# Fit the colour scale in the empty half, so the matrix cells can be wider.
colourbar_axis = fig.add_axes([0.53, 0.79, 0.39, 0.026])
colourbar = fig.colorbar(heatmap, cax=colourbar_axis, orientation="horizontal")
colourbar.set_label("Spearman correlation", labelpad=4)
colourbar.ax.xaxis.set_label_position("top")
colourbar.set_ticks([-1, 0, 1])
colourbar.outline.set_visible(False)
saveFigure(fig, "figure_B3")


# ===============================================================================================
# 7. Normalise the 24 hours of each day
# ===============================================================================================


def perDayNormalisation(df, col_date, columns):

    values = df[columns]
    daily = values.groupby(df[col_date])
    day_mean = daily.transform("mean")
    day_std = daily.transform("std", ddof=0)

    # Use the same population standard deviation as the model preprocessing.
    return (values - day_mean) / day_std


normalised_features = perDayNormalisation(hourly_features, "local_date", continuous_columns)


# ===============================================================================================
# 8. Fit standardisation and min–max on the ID tuning training days
# ===============================================================================================


df_tune = dataloader("dataset_thesis_polish_grid_split_tune_five_seeds.parquet")
train_dates = df_tune.loc[df_tune["role_id"] == "train", "local_date"]
train_mask = hourly_features["local_date"].isin(train_dates)
train_features = hourly_features.loc[train_mask, continuous_columns]

# Fit on the tuning training subset; plot both periods with the same parameters.
model_features = hourly_features[continuous_columns]
minimum_scaler = MinMaxScaler().fit(train_features)
standard_scaler = StandardScaler().fit(train_features)
minmax_features = pd.DataFrame(
    minimum_scaler.transform(model_features), index=model_features.index,
    columns=continuous_columns,
)
standardised_features = pd.DataFrame(
    standard_scaler.transform(model_features), index=model_features.index,
    columns=continuous_columns,
)

# Convert the raw load features from MW to GW for their axes.
raw_features = model_features.copy()
raw_units = ["GW"] * 8 + ["°C", "%", "°C"]
for index, column in enumerate(continuous_columns):
    if raw_units[index] == "GW":
        raw_features[column] = raw_features[column] / 1000

feature_names = [
    "Day-ahead load forecast D", "Day-ahead load forecast D−1",
    "Actual load D−2", "Actual load D−3", "Actual load D−4",
    "Actual load D−5", "Actual load D−6", "Actual load D−7",
    "Temperature D", "Relative humidity D", "Temperature D−1",
]


# ===============================================================================================
# 9. Compare the distributions of 2016–2021 and 2022
# ===============================================================================================


def periodDensities(values, period_masks):

    # Use one bandwidth per panel, with enough room for the curve tails.
    pooled_density = gaussian_kde(values)
    bandwidth = np.sqrt(pooled_density.covariance[0, 0])
    lower = values.min() - 3.5 * bandwidth
    upper = values.max() + 3.5 * bandwidth
    plot_range = np.linspace(lower, upper, 250)
    densities = []

    for mask in period_masks:
        period_values = values.loc[mask]
        bandwidth_factor = bandwidth / period_values.std(ddof=1)
        period_density = gaussian_kde(period_values, bw_method=bandwidth_factor)
        densities.append(period_density(plot_range))

    return plot_range, densities


years = hourly_features["seasonal_year"]
period_masks = [years.between(2016, 2021), years.eq(2022)]
period_labels = ["2016–2021", "2022"]
variants = [raw_features, minmax_features, standardised_features, normalised_features]
feature_densities = {}

for column in continuous_columns:
    # Evaluate once and reuse the curves in the overview and the appendix.
    densities = []
    for variant in variants:
        densities.append(periodDensities(variant[column], period_masks))
    feature_densities[column] = densities

# ===============================================================================================
# 10. Plot all four variants for one feature
# ===============================================================================================


def plotFeatureDensities(fig, feature_spec, feature_index, show_panel_letters=False):

    column = continuous_columns[feature_index]
    titles = [
        f"Raw values ({raw_units[feature_index]})", "Min–max scaling",
        "Standardization", "Instance normalization",
    ]
    panel_letters = ["A", "B", "C", "D"]
    axes = feature_spec.subplots()

    for variant_index, ax in enumerate(axes.flat):
        plot_range, densities = feature_densities[column][variant_index]
        for index, label in enumerate(period_labels):
            # Shade the smooth curves so there are no steps behind their peaks.
            ax.fill_between(plot_range, 0, densities[index], color=colours[index], alpha=0.10)
            addSeries(ax, plot_range, densities[index], index, label=label)

        title = titles[variant_index]
        if show_panel_letters:
            title = panel_letters[variant_index] + "  " + title
        ax.set_title(title, loc="left", pad=4)
        ax.set_xlim(plot_range[0], plot_range[-1])
        ax.set_ylim(bottom=0)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=2))
        styleAxes(ax)

    return axes


def addPeriodLegend(fig, ax):

    # The standard legend with a frame, in one row below the panels and outside the plot area.
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", bbox_to_anchor=(0.57, 0.01),
        ncol=2, frameon=True, handlelength=1.5, columnspacing=1.2,
    )


# Show the day-ahead forecast because it also forms the basis of the baseline.
forecast_index = continuous_columns.index("forecasted_load")
fig = plt.figure(figsize=(figure_width, 3.35))
overview_grid = fig.add_gridspec(
    2, 2, left=0.17, right=0.97, bottom=0.22, top=0.83,
    hspace=0.66, wspace=0.40,
)
axes = plotFeatureDensities(fig, overview_grid, forecast_index, show_panel_letters=True)
fig.suptitle(feature_names[forecast_index], x=0.57, y=0.985)
fig.supylabel("Density", x=0.015)
addPeriodLegend(fig, axes[0, 0])
saveFigure(fig, "figure_6")


# ===============================================================================================
# 11. Plot the four variants for one feature of each other type in Appendix B
# ===============================================================================================
# NOTE: Figure 6 shows the forecast. The appendix adds one past load, temperature and humidity.
# The other lags behave like these three, so they are not repeated.


appendix_columns = ["actual_load_2", "temperature_c", "humidity"]
num_features = len(appendix_columns)
fig = plt.figure(figsize=(figure_width, 0.75 + num_features * 1.95))
page_grid = fig.add_gridspec(
    num_features, 1, left=0.17, right=0.97,
    bottom=0.72 / fig.get_figheight(), top=1 - 0.58 / fig.get_figheight(),
    hspace=0.69,
)

for row, column in enumerate(appendix_columns):
    feature_index = continuous_columns.index(column)
    block = page_grid[row]
    block_axes = block.subgridspec(2, 2, hspace=0.94, wspace=0.40)
    axes = plotFeatureDensities(fig, block_axes, feature_index)
    box = block.get_position(fig)
    fig.text(
        box.x0, box.y1 + 0.29 / fig.get_figheight(),
        feature_names[feature_index], va="bottom", fontweight="bold",
    )
    if row == 0:
        addPeriodLegend(fig, axes[0, 0])

fig.supylabel("Density", x=0.015)
saveFigure(fig, "figure_B4")
