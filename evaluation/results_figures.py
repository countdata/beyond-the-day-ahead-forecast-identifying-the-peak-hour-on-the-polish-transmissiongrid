import pandas as pd
import matplotlib.pyplot as plt
from paths import dataloader, repoRoot, setPlotStyle, saveFigure
from paths import colours, crimson, figure_width


# ===============================================================================================
# 1. Read the test comparisons with the TSO baseline
# ===============================================================================================
# NOTE: The output of results_test.py, one row per model and season. x_top1 is the model,
# y_top1 is the TSO baseline and difference is the model minus the baseline.
# NOTE: This script redraws the figures of the main text. Only the timing errors of the TSO
# baseline are calculated here, in section 4, because they are not in an output table.


folder_results = repoRoot() + "results/evaluation/"

df_id = dataloader(folder_results + "sq1_table_id_vs_tso.csv")
df_cs = dataloader(folder_results + "sq2_table_cs_vs_tso.csv")
df_id = df_id.copy()
df_cs = df_cs.copy()

seasons = ["winter", "spring", "summer", "autumn"]
# RF = Random Forest, IT = InceptionTime, TST = Transformer
models = ["random_forest", "inception_time", "TST"]
model_labels = ["RF", "IT", "TST"]


# ===============================================================================================
# 2. Figure settings
# ===============================================================================================
# NOTE: The colours, Garamond font, axes and save settings are loaded from paths.py.


setPlotStyle()


# ===============================================================================================
# 3. ID and CS top-1 accuracy against the TSO baseline
# ===============================================================================================
# NOTE: Top row ID, bottom row CS, one panel per season. The bar is the model and the red line
# is the TSO baseline of that season, drawn per bar as in the CS against ID figure.
# NOTE: The label is the difference in whole percentage points. A difference that rounds to
# zero is shown as 0, without a sign.


def plotScoresBaseline(df_id, df_cs, col_season, col_model, seasons, models, model_labels):

    setups = {"ID": df_id, "CS": df_cs}

    # Two rows of four panels, with the same axes for comparison.
    fig, axs = plt.subplots(
        2, 4, figsize=(figure_width, 3.75), sharex=True, sharey=True
    )
    fig.subplots_adjust(
        left=0.105, right=0.99, bottom=0.2, top=0.93,
        wspace=0.14, hspace=0.3,
    )

    for r, (setup, df_setup) in enumerate(setups.items()):
        for i, season in enumerate(seasons):
            # only the three models of this season
            df_season = df_setup.loc[df_setup[col_season] == season]
            df_season = df_season.set_index(col_model)

            for m, model in enumerate(models):
                row = df_season.loc[model]

                # bar: the top-1 of the model. red line: the TSO baseline
                axs[r, i].bar(m, row["x_top1"], width=0.7, color=colours[m])
                axs[r, i].hlines(
                    row["y_top1"], m - 0.48, m + 0.48,
                    color=crimson, linewidth=1.6, zorder=3,
                )

                # the difference above the bar and the line
                difference = round(row["difference"])
                if difference == 0:
                    label = "0"
                else:
                    label = f"{difference:+.0f}".replace("-", "−")
                position = max(row["x_top1"], row["y_top1"]) + 3
                axs[r, i].text(m, position, label, ha="center", va="bottom")

            axs[r, i].set_xlim(-0.6, 2.6)
            axs[r, i].set_ylim(0, 100)
            axs[r, i].set_xticks(range(3), model_labels)
            axs[r, i].set_yticks([0, 50, 100])
            axs[r, i].tick_params(axis="x", length=0)
            axs[r, i].tick_params(axis="y", length=2.5, width=0.5)

        axs[r, 0].set_ylabel(f"{setup} top-1 (%)")

    # the season only above the top row
    for i, season in enumerate(seasons):
        axs[0, i].set_title(season.title(), loc="left", pad=3, fontweight="bold")

    # The standard legend with a frame, in one row below the panels and outside the plot area.
    handle = plt.Line2D([0], [0], color=crimson, linewidth=1.6)
    fig.legend(
        [handle], ["TSO baseline"], loc="lower center", bbox_to_anchor=(0.5475, 0.01),
        ncol=1, frameon=True, handlelength=1.5,
    )

    return fig


fig = plotScoresBaseline(
    df_id, df_cs, "season", "model", seasons, models, model_labels
)
saveFigure(fig, "id_cs_vs_tso")


# ===============================================================================================
# 4. Timing errors of the TSO baseline
# ===============================================================================================
# NOTE: Same rule as in results_test.py. The hour with the highest forecasted load is the
# prediction of the TSO baseline. If k hours tie for the highest forecast, each receives 1/k of
# the day.
# NOTE: error = predicted hour minus observed peak hour. Negative is too early, positive is
# too late. The shares are in percent of the test days of the season.


def tsoHourErrors(df, df_test, col_date, col_hour, col_forecast, col_rank, col_season):

    df_hours = df[[col_date, col_hour, col_forecast, col_rank]].copy()
    df_hours[col_date] = pd.to_datetime(df_hours[col_date])

    # only the test days, with their season
    df_dates = df_test[[col_date, col_season]].drop_duplicates().copy()
    df_dates[col_date] = pd.to_datetime(df_dates[col_date])
    df_hours = df_hours.merge(df_dates, on=col_date)

    # the observed peak hour of every day
    df_peak = df_hours.loc[df_hours[col_rank] == 1, [col_date, col_hour]]
    df_peak = df_peak.rename(columns={col_hour: "peak_hour"})

    # the hours with the highest forecast, each with its 1/k share of the day
    highest = df_hours.groupby(col_date)[col_forecast].transform("max")
    df_first = df_hours.loc[df_hours[col_forecast] == highest].copy()
    df_first["weight"] = 1 / df_first.groupby(col_date)[col_hour].transform("count")
    df_first = df_first.merge(df_peak, on=col_date)

    error = df_first[col_hour] - df_first["peak_hour"]
    df_first["group"] = "correct"
    df_first.loc[error == -1, "group"] = "1 hour early"
    df_first.loc[error <= -2, "group"] = "2+ hours early"
    df_first.loc[error == 1, "group"] = "1 hour late"
    df_first.loc[error >= 2, "group"] = "2+ hours late"

    # share of the test days per group, in percent
    df_groups = df_first.pivot_table(
        index=col_season, columns="group", values="weight", aggfunc="sum", fill_value=0
    )
    df_groups = df_groups.div(df_groups.sum(axis=1), axis=0) * 100

    return df_groups.reset_index()


df_hours = dataloader("random_forest_data.parquet")
df_test = dataloader(
    repoRoot() + "results/RF_refit_five_seeds/"
    "role_id_instance_normalisation_seed42_no_weights/test_days.csv"
)

df_tso_groups = tsoHourErrors(
    df_hours, df_test, "local_date", "hour", "forecasted_load", "rank_actual", "seasons"
)
df_tso_groups["model"] = "random_forest"
df_tso_groups["setup"] = "TSO"

# the timing errors of the models, from results_test.py
df_groups = dataloader(folder_results + "sq1_sq2_table_hour_errors.csv")
df_groups = pd.concat([df_tso_groups, df_groups], ignore_index=True)

print(df_groups.loc[df_groups["model"] == "random_forest"].round(1))


# ===============================================================================================
# 5. Size and direction of the timing error, TSO baseline above ID and CS
# ===============================================================================================
# NOTE: One panel per season with three rows: TSO baseline, ID and CS of one model. Left of the
# red line is too early, right is too late. Light grey is one hour off, black is two hours or
# more. The correct days are left out, they are in the score table.


def plotHourErrorsBaseline(df_groups, col_season, col_setup, col_model, seasons, model):

    setups = ["TSO", "ID", "CS"]
    near = colours[2]
    far = colours[0]

    fig, axs = plt.subplots(
        1, 4, figsize=(figure_width, 2.3), sharex=True, sharey=True
    )
    fig.subplots_adjust(
        left=0.075, right=0.99, bottom=0.44, top=0.89, wspace=0.08,
    )

    df_model = df_groups.loc[df_groups[col_model] == model]

    for i, season in enumerate(seasons):
        df_season = df_model.loc[df_model[col_season] == season]
        df_season = df_season.set_index(col_setup)

        for k, setup in enumerate(setups):
            row = df_season.loc[setup]

            # too early to the left of zero, too late to the right
            axs[i].barh(k, -row["1 hour early"], height=0.75, color=near)
            axs[i].barh(
                k, -row["2+ hours early"], left=-row["1 hour early"],
                height=0.75, color=far,
            )
            axs[i].barh(k, row["1 hour late"], height=0.75, color=near)
            axs[i].barh(
                k, row["2+ hours late"], left=row["1 hour late"],
                height=0.75, color=far,
            )

        axs[i].axvline(0, color=crimson, linewidth=0.8)
        axs[i].set_title(season.title(), loc="left", pad=3, fontweight="bold")
        axs[i].set_yticks(range(3), setups)
        axs[i].set_xlim(-50, 50)
        axs[i].set_xticks([-40, 0, 40], ["−40", "0", "+40"])
        axs[i].set_ylim(2.6, -0.6)
        axs[i].tick_params(axis="y", length=0)
        axs[i].tick_params(axis="x", length=2.5, width=0.5)
        axs[i].spines["left"].set_visible(False)

    fig.supxlabel("Test days (%), − too early, + too late", x=0.5325, y=0.2)

    # The standard legend with a frame, in one row below the panels and outside the plot area.
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=near),
        plt.Rectangle((0, 0), 1, 1, color=far),
    ]
    fig.legend(
        handles, ["1 hour off", "2 hours or more off"], loc="lower center",
        bbox_to_anchor=(0.5325, 0.01), ncol=2, frameon=True, handlelength=1.5,
    )

    return fig


fig = plotHourErrorsBaseline(
    df_groups, "seasons", "setup", "model", seasons, "random_forest"
)
saveFigure(fig, "timing_errors_rf")
