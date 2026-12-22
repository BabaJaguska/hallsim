"""Calibrate the multi-hallmark composite against GSE248823.

The end-to-end calibration demo. Two published SBML models (DallePezze 2014 +
Geva-Zatorsky 2006), stitched by literature-grounded coupling edges, fit
against etoposide-DDIS ± rapamycin transcriptomics.

``run`` evaluates the composite out-of-the-box against every arm and writes
the OOB concordance table + trajectory figures — no fitting. ``--calibrate``
continues into the fit: it reuses that OOB evaluation as the pre-fit baseline,
fits the mechanism parameters (one per reporter axis, plus GZ06's control-side
alpha_x) on the DDIS-vs-control arm, evaluates
concordance on the held-out rapamycin arm with a magnitude-aware log2
fold-change loss, and writes the before/after comparison figures.

    simulate demo multi-hallmark run
    simulate demo multi-hallmark calibrate

``run`` downloads GSE248823 from GEO into data/FibroblastsDNA_dmg_Rapamycin/
on first use (``fetch-data`` does only that); offline it runs unscored. The
SBML models download from BioModels on first import and cache locally.
"""

from __future__ import annotations

import argparse
import functools
import json
import logging
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from hallsim.process import read_param, split_param_address
from hallsim.calibration import (  # noqa: E402
    Arm,
    CalibrationProblem,
    Condition,
    FitParam,
    load_checkpoint,
)
from hallsim.calibration_report import (  # noqa: E402
    format_table,
    plot_history,
    rows_by_gene,
    save_outputs,
)
from hallsim.io import file_sha256, make_run_dir  # noqa: E402
from dataclasses import replace as dc_replace  # noqa: E402
from hallsim.handles import with_handles  # noqa: E402
from demos.models.hallmarks import HALLMARK_REGISTRY  # noqa: E402
from hallsim.scheduler import Scheduler  # noqa: E402
from hallsim.sweep import points_from_variants  # noqa: E402
from hallsim.gene_reporters import (  # noqa: E402
    GeneExpressionDataset,
    fetch_geo_series,
)
from demos.models.multi_hallmark import (  # noqa: E402
    MULTI_HALLMARK_REPORTERS,
    PROTEOSTASIS_REPORTERS,
    MULTI_HALLMARK_GRID as GRID,
    build_multi_hallmark_composite,
    GZ06_ALPHA_X_CONTROL,
    GZ06_ALPHA_X_DAMAGED,
    RAPA_INTERVENTION_DAY,
    DDIS_ETOPOSIDE_DOSE_WINDOW,
)


def _annotate_interventions(ax, arm: str) -> None:
    """Shade the etoposide dose window and mark the rapamycin step, so the
    experimental protocol is visible on the trajectory. The dose applies to
    every damaged arm (all but the control); rapamycin is added at washout on
    the rapamycin arm only."""
    treated = arm.split("_vs_")[0].lower()  # "DDIS_vs_ctrl" -> "ddis"
    damaged = treated != "ctrl"
    if damaged and DDIS_ETOPOSIDE_DOSE_WINDOW is not None:
        t0, t1 = DDIS_ETOPOSIDE_DOSE_WINDOW
        ax.axvspan(
            t0,
            t1,
            color="#e8a33d",
            alpha=0.15,
            lw=0,
            zorder=0,
            label="etoposide",
        )
    if "rapa" in treated:
        ax.axvline(
            RAPA_INTERVENTION_DAY,
            color="#2a78d6",
            ls=":",
            lw=1.1,
            zorder=1,
            label="rapamycin",
        )


ROOT = Path(__file__).resolve().parent.parent
GEO_ACCESSION = "GSE248823"
DATA_DIR = ROOT / "data" / "FibroblastsDNA_dmg_Rapamycin"
SERIES_MATRIX = DATA_DIR / f"{GEO_ACCESSION}_series_matrix.txt"
PLATFORM = DATA_DIR / "GPL17586-45144.txt"

RUN_NAME = "multi_hallmark_calibrate"

#: Horizon for the unscored run. The scored path takes its query times
#: from the dataset; with no dataset there is none to take, so this is
#: the experiment's own endpoint (day 14).
UNSCORED_T_END = 14.0


# GSE248823 columns: etoposide DDIS sampled at D00 (baseline), D07, D14,
# and etoposide + rapamycin at D07, D14 (2 replicates each). We fit the
# whole D07 + D14 time course, not just the endpoint.
SAMPLE_POSITION_GROUPS = {
    "ETOPOSIDE_D00": [0, 1],
    "ETOPOSIDE_D07": [2, 3],
    "ETOPOSIDE_D14": [4, 5],
    "ETOPOSIDE_RAPA_D07": [6, 7],
    "ETOPOSIDE_RAPA_D14": [8, 9],
}

# The HRAS oncogene-induced arm is gone. It was wired to the same severities
# as DDIS, so the composite produced a bit-identical trajectory (max|Δ| = 0)
# and its "concordance" scored one model output against a second dataset. The
# composite has no oncogene-specific mechanism; until it does, there is
# nothing for that arm to test.
ARMS = ["DDIS_vs_ctrl", "RAPA_vs_ctrl"]

# GZ06 starts at p53 x=0; without this the day-0 reference sits in its startup.
PREROLL_DAYS = 1.0

# Each arm reads against its own day 0; the rapamycin culture's day 0 is the
# etoposide day 0, since the drug goes in on day 2.
ARM_SPECS = {"DDIS_vs_ctrl": Arm("DDIS"), "RAPA_vs_ctrl": Arm("RAPA")}
ARM_CONDITIONS = {arm: a.condition for arm, a in ARM_SPECS.items()}


# What `calibrate` fits unless `--fit` names otherwise: one parameter on
# each reporter's path — DallePezze's SA-β-gal decay and CDKN1A
# transcription, Geva-Zatorsky's Mdm2 degradation — and DallePezze's DNA
# repair, which the identifiability screen adds. The mTORC1→synthesis gain
# is declared but not fitted: with HSPA1A the only Proctor reporter the
# data leave it at 3.3 decades and it never moves.
DEFAULT_FIT = (
    "sa_beta_gal_decay",
    "CDKN1A_transcr",
    "mdm2_degradation",
    "dna_repair",
)


@functools.lru_cache(maxsize=None)
def oscillatory_window(margin: float = 0.05) -> tuple[float, float]:
    """The Mdm2-degradation interval in which the treated arm's p53 still
    pulses: between GZ06's two Hopf points on that axis at the damaged
    ``alpha_x``, located by the framework's continuation, shrunk by
    ``margin`` on each side. A fit may move the oscillator inside its
    regime, not out of it — leaving the window would change what the
    published model *is*, which is a modelling decision, not a parameter."""
    from demos.multi_hallmark_hybrid import hopf_points

    lo, hi = sorted(hopf_points("alpha_y", alpha_x=GZ06_ALPHA_X_DAMAGED))
    return (lo * (1.0 + margin), hi * (1.0 - margin))


def _default_fit_params(composite, published, clamp: bool = True) -> dict:
    """The fitted set: one parameter per reporter axis the data constrains,
    each with a log-normal MAP prior at its published or placed value, plus
    the mTORC1→synthesis gain into Proctor 2007. Proteasome activity k69 is
    excluded by the reporter identifiability check. ``clamp`` boxes Mdm2
    degradation into :func:`oscillatory_window`; off, the fit may leave
    the oscillatory regime and the run's ``config.json`` records no clamp."""
    params = {
        "sa_beta_gal_decay": FitParam(
            "dp14",
            "parameters.sen_ass_beta_gal_dec",
            prior=0.1548,
            prior_sigma=0.5,
        ),
        "CDKN1A_transcr": FitParam(
            "dp14",
            "parameters.CDKN1A_transcr_by_FoxO3a_n_DNA_damage",
            prior=0.085,
            prior_sigma=0.5,
        ),
        # GZ06's Mdm2 degradation: the only knob on MDM2's own path, and
        # the most identifiable parameter in the fit.
        "mdm2_degradation": FitParam(
            "gz06",
            "parameters.alpha_y",
            prior=published("gz06", "alpha_y"),
            prior_sigma=0.5,
            clamp=oscillatory_window() if clamp else None,
        ),
        # DallePezze's DNA repair: how long the etoposide damage, and with
        # it p53's pulsing, persists. The whole-composite screen added it
        # to the hypothesis set (2026-09-12).
        "dna_repair": FitParam(
            "dp14",
            "parameters.DNA_repair",
            prior=published("dp14", "DNA_repair"),
            prior_sigma=0.5,
        ),
        "alpha_x_control": FitParam(
            "damage_bridge",
            "basal",
            prior=GZ06_ALPHA_X_CONTROL,
            prior_sigma=0.5,
        ),
        # No parameter on BNIP3's path: FoxO3a synthesis (the most sensitive
        # of DP14's six) scales the level, not the time course, and fitting
        # it lowered the loss while sign agreement fell on three of four
        # arm-days (2026-09-07). DP14's active FoxO3a cannot rise under
        # damage; that is the model, not a parameter.
    }
    # k69 (proteasome activity) is left out: at the fit it moves no
    # reporter (structural, per the fit's identifiability check).
    params["mtor_synthesis_gain"] = FitParam(
        "mtor_synthesis",
        "gain",
        prior=float(composite.processes["mtor_synthesis"].gain),
        prior_sigma=0.5,
    )
    return params


# How hard rapamycin hits DallePezze's mTORC1 S2448 phosphorylation rate:
# severity -1 puts the rate at (1 - intensity) x published from day 2 on.
# This is a property of the drug at the dose GSE248823 used, not of the
# biology the composite predicts, and the etoposide arm cannot see it at all
# (severity 0 multiplies it by zero), so it can only come from the rapamycin
# arm or from a dose-response the deposits do not carry.
RAPA_INTENSITY = 0.5


def _registry_with_intensity(intensity: float) -> dict:
    """The hallmark registry with the rapamycin intensity set. Everything
    else is :data:`demos.models.hallmarks.HALLMARK_REGISTRY` unchanged."""
    handle = HALLMARK_REGISTRY["Deregulated Nutrient Sensing"]
    mappings = [
        (
            dc_replace(m, slope=dc_replace(m.slope, init=float(intensity)))
            if m.process_name == "rapamycin_drive"
            else m
        )
        for m in handle.mappings
    ]
    return {
        **HALLMARK_REGISTRY,
        "Deregulated Nutrient Sensing": dc_replace(handle, mappings=mappings),
    }


def build_problem(
    composite=None,
    readouts=None,
    equilibrate: bool = False,
    parameters=None,
    fitted: tuple | None = None,
    rapa_intensity: float | None = None,
    clamp: bool = True,
) -> CalibrationProblem:
    """The calibration problem. ``parameters`` overrides the fitted set,
    which is what an identifiability screen varies. ``fitted`` names exactly
    which members of the default set to fit — the one list there is: a
    smaller fit declares it, and scoring a saved fit passes the set that fit
    had. Everything not named stays at its placed value. ``clamp=False``
    lifts the box on Mdm2 degradation."""
    ds = (
        GeneExpressionDataset.from_series_matrix(
            SERIES_MATRIX,
            PLATFORM,
            sample_position_groups=SAMPLE_POSITION_GROUPS,
        )
        if SERIES_MATRIX.exists()
        else None
    )
    if composite is None:
        composite = build_multi_hallmark_composite()
    if readouts is None:
        readouts = list(MULTI_HALLMARK_REPORTERS) + PROTEOSTASIS_REPORTERS

    def published(process: str, field: str) -> float:
        """The deposit's own value, as the MAP prior centre."""
        return float(composite.processes[process].parameters[field])

    # Each fit param is read by ≥1 reporter and has a log-normal MAP prior.
    # See docs/calibration.md: coupling-edge priors, why the p53 reporters read RMS.
    # Screened 2026-09-05 over all 84 calibratable candidates
    # (`identifiability.sensitivity_jacobian`); 33 are numerically flat.
    # Selecting the top 5 by Gauss-Newton loss reduction was measured to
    # OVERFIT — better on the fit arm at D07, held-out worse than not
    # fitting at all — and the identifiability verdict predicted it: that
    # set had 0 identifiable parameters against this one's 2. Rank by
    # loss reduction, but keep only what the data constrains.
    params = (
        parameters
        if parameters is not None
        else _default_fit_params(composite, published, clamp=clamp)
    )
    if fitted is not None:
        # A name outside the declared set is an address, ``process.key``, as
        # the screen names its candidates: any parameter of any member, with
        # a log-normal prior at its current value like the declared ones.
        for name in fitted:
            if name in params:
                continue
            try:
                proc_name, key = split_param_address(name, composite.processes)
            except (KeyError, ValueError):
                continue
            proc = composite.processes[proc_name]
            table = getattr(proc, "parameters", None)
            field = (
                f"parameters.{key}"
                if isinstance(table, dict) and key in table
                else key
            )
            params[name] = FitParam(
                proc_name,
                field,
                prior=float(read_param(proc, field)),
                prior_sigma=0.5,
            )
        unknown = sorted(set(fitted) - set(params))
        if unknown:
            raise KeyError(
                f"{unknown} are not in the fitted set {sorted(params)}"
            )
        params = {k: v for k, v in params.items() if k in fitted}

    return CalibrationProblem(
        composite=composite,
        readouts=readouts,
        conditions={
            "ctrl": Condition(
                "ctrl",
                {"Genomic Instability": 0.0},
            ),
            "DDIS": Condition(
                "DDIS",
                # No DNS key: etoposide perturbs DNA damage, not nutrient
                # sensing, so any mTOR change must emerge from the dynamics.
                # Homeostasis is not "mTOR off" — DP14's drive stays at basal.
                {"Genomic Instability": 1.0},
            ),
            # Rapamycin at washout: the rapamycin_drive StepSource carries the
            # switch time, the severity the post-step level of DP14's mTORC1
            # phosphorylation rate. Arms differ only in u(t).
            "RAPA": Condition(
                "RAPA",
                {
                    "Genomic Instability": 1.0,
                    "Deregulated Nutrient Sensing": -1.0,
                },
            ),
        },
        # Samples per arm per day. `arm_deltas` takes each arm's reference
        # from ARM_SPECS, so the data contrast tracks the model's. The
        # rapamycin culture's day-0 is the shared etoposide D00.
        # Empty when the dataset is absent: the composite, its conditions and
        # its reporters stand on their own, so everything except scoring works.
        data=(
            ds.arm_deltas(
                {
                    "DDIS_vs_ctrl": {
                        0.0: "ETOPOSIDE_D00",
                        7.0: "ETOPOSIDE_D07",
                        14.0: "ETOPOSIDE_D14",
                    },
                    "RAPA_vs_ctrl": {
                        0.0: "ETOPOSIDE_D00",
                        7.0: "ETOPOSIDE_RAPA_D07",
                        14.0: "ETOPOSIDE_RAPA_D14",
                    },
                },
                ARM_SPECS,
            )
            if ds is not None
            else {a: {} for a in ARMS}
        ),
        equilibrate=equilibrate,
        equilibration_condition="ctrl",
        arms=ARM_SPECS,
        params=params,
        notes={
            "dataset": "GSE248823 (bulk microarray, day 0/7/14, two replicates)",
            "dataset_sha256": (
                {p.name: file_sha256(p) for p in (SERIES_MATRIX, PLATFORM)}
                if ds is not None
                else None
            ),
            "rapa_intensity": (
                RAPA_INTENSITY if rapa_intensity is None else rapa_intensity
            ),
            "fitted": sorted(params),
        },
        fit_arms=["DDIS_vs_ctrl"],
        held_out_arms=["RAPA_vs_ctrl"],
        registry=_registry_with_intensity(
            RAPA_INTENSITY if rapa_intensity is None else rapa_intensity
        ),
        prior_weight=0.03,
        t_end=GRID.t_end,
        t_start=-PREROLL_DAYS,
        macro_dt=GRID.macro_dt,
        n_save=GRID.n_save,
    )


def plot(pre, post, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Arms may have different timepoints, so size the grid to the widest
    # arm and use each arm's own times.
    ncol = max(len(pre[a]) for a in ARMS)
    fig, axes = plt.subplots(
        len(ARMS),
        ncol,
        figsize=(6 * ncol, 4.5 * len(ARMS)),
        sharey=True,
        squeeze=False,
    )
    for ai, arm in enumerate(ARMS):
        atimes = sorted(pre[arm])
        for ti in range(ncol):
            ax = axes[ai][ti]
            if ti >= len(atimes):
                ax.axis("off")
                continue
            t = atimes[ti]
            pre_r = rows_by_gene(pre[arm][t])
            post_r = rows_by_gene(post[arm][t])
            genes = list(pre_r)
            x = np.arange(len(genes))
            w = 0.26
            ax.bar(
                x - w,
                [pre_r[g].delta_data for g in genes],
                w,
                label="measured",
                color="#333",
            )
            ax.bar(
                x,
                [pre_r[g].delta_sim for g in genes],
                w,
                label="model (out-of-box)",
                color="#bbb",
            )
            ax.bar(
                x + w,
                [post_r[g].delta_sim for g in genes],
                w,
                label="model (calibrated)",
                color="#2a7",
            )
            ax.axhline(0, color="k", lw=0.5)
            ax.set_xticks(x)
            ax.set_xticklabels(genes, rotation=45, ha="right")
            tag = "FIT" if arm == "DDIS_vs_ctrl" else "HELD-OUT"
            ax.set_title(f"{tag}: {arm} · day {t:g}")
    axes[0][0].set_ylabel("log2 fold-change")
    axes[0][0].legend(loc="best", fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)


def write_concordance_table(pre, post, out_dir: Path) -> None:
    """Per-arm ρ and mean|error|, out-of-box → calibrated, as a CSV and a
    colored PNG table (green where calibration improves on out-of-box, orange
    where it worsens). Fit and held-out arms are labelled. The no-change
    baseline stays in the summary JSON; it is a property of the constituent
    models, not of the calibration, so the table does not carry it."""
    import csv

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fit_arms = {"DDIS_vs_ctrl"}
    rows = []
    for arm in ARMS:
        tag = "fit" if arm in fit_arms else "held-out"
        short = arm.split("_")[0]
        for t in sorted(pre[arm]):
            rows.append(
                (
                    f"{short} ({tag})",
                    f"{t:g}",
                    pre[arm][t].spearman_r,
                    post[arm][t].spearman_r,
                    pre[arm][t].mean_abs_error,
                    post[arm][t].mean_abs_error,
                )
            )

    with open(
        out_dir / "concordance_table.csv", "w", newline="", encoding="utf-8"
    ) as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "arm",
                "day",
                "rho_oob",
                "rho_cal",
                "mean_abs_err_oob",
                "mean_abs_err_cal",
            ]
        )
        for arm, day, ro, rc, eo, ec in rows:
            w.writerow(
                [
                    arm,
                    day,
                    f"{ro:.3f}",
                    f"{rc:.3f}",
                    f"{eo:.3f}",
                    f"{ec:.3f}",
                ]
            )

    IMP, REG, DIM, INK = "#1a7f4b", "#c0552b", "#6b7280", "#1f2937"
    header = [
        "Arm",
        "Day",
        "ρ published",
        "ρ calibrated",
        "|err| published",
        "|err| calibrated",
    ]
    text, colors = [header], [[INK] * 6]
    for arm, day, ro, rc, eo, ec in rows:
        text.append(
            [arm, day, f"{ro:+.2f}", f"{rc:+.2f}", f"{eo:.2f}", f"{ec:.2f}"]
        )
        # calibrated against published in its own cell
        colors.append(
            [
                INK,
                INK,
                DIM,
                IMP if rc >= ro else REG,
                DIM,
                IMP if ec <= eo else REG,
            ]
        )

    fig, ax = plt.subplots(figsize=(11.5, 0.9 + 0.42 * len(text)))
    ax.axis("off")
    tbl = ax.table(
        cellText=text,
        cellLoc="center",
        loc="center",
        colWidths=[0.21, 0.08, 0.15, 0.16, 0.17, 0.18],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10.5)
    tbl.scale(1, 1.55)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#dcdcdc")
        if r == 0:
            cell.set_facecolor("#f2f3f5")
            cell.set_text_props(fontweight="bold", color=INK)
        else:
            cell.get_text().set_color(colors[r][c])
            if c == 0:
                cell.get_text().set_fontweight("bold")
    ax.set_title(
        "Calibrated vs published concordance\n"
        "green: calibration improves on published; orange: it worsens",
        fontsize=11,
        fontweight="bold",
        color=INK,
        loc="left",
        pad=14,
    )
    for ext in ("png", "pdf"):
        fig.savefig(
            out_dir / f"concordance_table.{ext}",
            dpi=200,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)
    print(f"wrote concordance_table.png/.csv -> {out_dir}", flush=True)


def write_reporter_table(pre, post, out_dir: Path) -> None:
    """Per-reporter measured / out-of-box / calibrated Δlog2FC, one row per
    (arm, day, gene). CSV covers every arm; the PNG renders the fit arm (DDIS)
    at each measured day, colored green where calibration shrinks |error| and
    orange where it grows (surfacing the per-reporter magnitude-vs-rank
    trade-offs the per-arm summary hides)."""
    import csv

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fit_arms = {"DDIS_vs_ctrl"}
    rows = []  # (arm_short, tag, day, gene, data, oob, cal)
    for arm in ARMS:
        tag = "fit" if arm in fit_arms else "held-out"
        for t in sorted(pre[arm]):
            pr = rows_by_gene(pre[arm][t])
            po = rows_by_gene(post[arm][t])
            for g in pr:
                rows.append(
                    (
                        arm.split("_")[0],
                        tag,
                        t,
                        g,
                        pr[g].delta_data,
                        pr[g].delta_sim,
                        po[g].delta_sim,
                    )
                )

    with open(
        out_dir / "reporter_table.csv", "w", newline="", encoding="utf-8"
    ) as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "arm",
                "tag",
                "day",
                "gene",
                "measured",
                "model_oob",
                "model_cal",
                "abserr_oob",
                "abserr_cal",
            ]
        )
        for arm, tag, t, g, d, o, c in rows:
            w.writerow(
                [
                    arm,
                    tag,
                    f"{t:g}",
                    g,
                    f"{d:+.4f}",
                    f"{o:+.4f}",
                    f"{c:+.4f}",
                    f"{abs(o - d):.4f}",
                    f"{abs(c - d):.4f}",
                ]
            )

    IMP, REG, DIM, INK = "#1a7f4b", "#c0552b", "#6b7280", "#1f2937"
    header = [
        "Gene",
        "Day",
        "measured",
        "model(oob)",
        "model(cal)",
        "|err| oob->cal",
    ]
    text, colors = [header], [[INK] * 6]
    for arm, tag, t, g, d, o, c in rows:
        if arm != "DDIS":
            continue
        eo, ec = abs(o - d), abs(c - d)
        text.append(
            [
                g,
                f"{t:g}",
                f"{d:+.3f}",
                f"{o:+.3f}",
                f"{c:+.3f}",
                f"{eo:.2f}->{ec:.2f}",
            ]
        )
        colors.append(
            [
                INK,
                INK,
                DIM,
                DIM,
                IMP if ec <= eo else REG,
                IMP if ec <= eo else REG,
            ]
        )

    fig, ax = plt.subplots(figsize=(9.0, 0.55 + 0.4 * len(text)))
    ax.axis("off")
    tbl = ax.table(
        cellText=text,
        cellLoc="center",
        loc="center",
        colWidths=[0.16, 0.08, 0.16, 0.18, 0.18, 0.20],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1, 1.5)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#dcdcdc")
        if r == 0:
            cell.set_facecolor("#f2f3f5")
            cell.set_text_props(fontweight="bold", color=INK)
        else:
            cell.get_text().set_color(colors[r][c])
            if c == 0:
                cell.get_text().set_fontweight("bold")
    ax.set_title(
        "Per-reporter concordance — DDIS (fit arm), out-of-the-box "
        "vs calibrated",
        fontsize=12,
        fontweight="bold",
        color=INK,
        loc="left",
        pad=14,
    )
    for ext in ("png", "pdf"):
        fig.savefig(
            out_dir / f"reporter_table.{ext}",
            dpi=200,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)
    print(f"wrote reporter_table.png/.csv -> {out_dir}", flush=True)


# ── OOB-immediate figures (written before the fit, for review while training) ─
_ARM_STYLE = {
    "DDIS_vs_ctrl": ("#c0392b", "DDIS"),
    "RAPA_vs_ctrl": ("#2a78d6", "RAPA"),
}


def fig_oob_overview(
    problem,
    params,
    out_dir: Path,
    stem="oob_overview",
    title="Out-of-the-box: reporter trajectories vs data",
) -> None:
    """Per reporter, every arm's model trajectory (from ``params``) + its data —
    all conditions in one figure, so there is something to read while the fit
    trains. Reuses the loss's own ``predicted`` (starts at t>0; the t=0
    window-mean degeneracy is a plotting-only artifact)."""
    genes = [r.key for r in problem.readouts]
    n, ncol = len(genes), 3
    nrow = -(-n // ncol)
    qt = np.arange(0.1, problem.t_end + 1e-6, 0.1)
    line_arms = list(_ARM_STYLE)
    lfc = {
        a: np.asarray(problem.predicted(params, a, jnp.asarray(qt)))
        for a in line_arms
    }
    fig, axes = plt.subplots(
        nrow, ncol, figsize=(11, 3.2 * nrow), sharex=True, squeeze=False
    )
    axf = axes.ravel()
    for i, ax in enumerate(axf):
        if i >= n:
            ax.axis("off")
            continue
        g = genes[i]
        ax.axhline(0, color="#e6e6e2", lw=1.2, zorder=0)
        for a, (col, lbl) in _ARM_STYLE.items():
            if a in lfc:
                ax.plot(qt, lfc[a][i], color=col, lw=1.7, label=lbl)
            dts = sorted(problem.data.get(a, {}))
            if dts:
                ax.plot(
                    [0.0] + list(dts),
                    [0.0] + [float(problem.data[a][t][g]) for t in dts],
                    "o",
                    color=col,
                    ms=5,
                )
        ax.set_title(g, fontsize=11, fontweight="bold", loc="left")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        if i % ncol == 0:
            ax.set_ylabel("log2 fold-change")
        if i >= n - ncol:
            ax.set_xlabel("day")
    axf[0].legend(fontsize=8, loc="best", frameon=False)
    fig.suptitle(title, fontsize=12.5, x=0.02, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{stem}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {stem}.png -> {out_dir}", flush=True)


def write_oob_table(pre, out_dir: Path) -> None:
    """OOB per-arm concordance (sign, rho, mean|err|) as a small table."""
    header = ["Arm", "Day", "sign", "ρ", "mean|err|"]
    text = [header]
    for arm in ARMS:
        tag = "fit" if arm == "DDIS_vs_ctrl" else "held-out"
        for t in sorted(pre[arm]):
            r = pre[arm][t]
            n_ok = sum(x.sign_match for x in r.rows)
            text.append(
                [
                    f"{arm.split('_')[0]} ({tag})",
                    f"{t:g}",
                    f"{n_ok}/{r.n_compared}",
                    f"{r.spearman_r:+.2f}",
                    f"{r.mean_abs_error:.2f}",
                ]
            )
    fig, ax = plt.subplots(figsize=(7, 0.5 + 0.42 * len(text)))
    ax.axis("off")
    tbl = ax.table(cellText=text, cellLoc="center", loc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10.5)
    tbl.scale(1, 1.55)
    for (rr, _), cell in tbl.get_celld().items():
        cell.set_edgecolor("#dcdcdc")
        if rr == 0:
            cell.set_facecolor("#f2f3f5")
            cell.set_text_props(fontweight="bold")
    ax.set_title(
        "Out-of-the-box concordance",
        fontsize=12.5,
        fontweight="bold",
        loc="left",
        pad=12,
    )
    for ext in ("png", "pdf"):
        fig.savefig(
            out_dir / f"oob_concordance_table.{ext}",
            dpi=200,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)
    print(f"wrote oob_concordance_table.png -> {out_dir}", flush=True)


# Representative internal state per constituent — the "what's happening inside"
# view, independent of the reporter mapping.
_CONSTITUENT_STATES = [
    ("gz06/x", "GZ06 p53 (x)"),
    ("gz06/y", "GZ06 Mdm2 (y)"),
    ("dp14/DNA_damage", "DP14 DNA damage"),
    ("dp14/ROS", "DP14 ROS"),
    ("dp14/FoxO3a", "DP14 FoxO3a"),
    ("dp14/mTORC1_pS2448", "DP14 mTORC1-P"),
    ("dp14/Mito_mass_new", "DP14 new mito mass"),
]


def fig_constituents(
    problem,
    init,
    final,
    out_dir: Path,
    cond="DDIS",
    stem="constituents_DDIS_pre_vs_post",
) -> None:
    """Constituent internal states, pre- vs post-fit, for one condition — the
    dynamics behind the reporters (not a fit quantity)."""
    pre = problem.trajectories(init, n_save=200)[cond]
    post = problem.trajectories(final, n_save=200)[cond]
    states = [
        (p, lbl) for p, lbl in _CONSTITUENT_STATES if pre.get(p) is not None
    ]
    n, ncol = len(states), 3
    nrow = -(-n // ncol)
    ts = np.asarray(pre.ts)
    fig, axes = plt.subplots(
        nrow, ncol, figsize=(12, 3.0 * nrow), sharex=True, squeeze=False
    )
    axf = axes.ravel()
    for i, ax in enumerate(axf):
        if i >= n:
            ax.axis("off")
            continue
        path, lbl = states[i]
        ax.plot(
            ts,
            np.asarray(pre.get(path)),
            color="#9a9a95",
            lw=1.6,
            ls=(0, (4, 2)),
            label="pre-fit",
        )
        ax.plot(
            ts,
            np.asarray(post.get(path)),
            color="#2a78d6",
            lw=2.0,
            label="calibrated",
        )
        _annotate_interventions(ax, cond)
        ax.set_title(lbl, fontsize=10.5, fontweight="bold", loc="left")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        if i >= n - ncol:
            ax.set_xlabel("day")
    axf[0].legend(fontsize=8, loc="best", frameon=False)
    fig.suptitle(
        f"Constituent states, {cond}: pre vs post-fit",
        fontsize=12.5,
        x=0.02,
        ha="left",
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    for ext in ("png", "pdf"):
        out_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_dir / f"{stem}.{ext}", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {stem}.png -> {out_dir}", flush=True)


def run_oob(problem, params, out_dir: Path):
    """Composite out-of-the-box: per-arm concordance + the immediate figures,
    written before any fit. Returns the evaluation so the calibrate path can
    reuse it as its pre-fit baseline instead of re-simulating."""
    print("[oob] out-of-the-box concordance + figures ...", flush=True)
    pre = problem.evaluate(params)
    for arm in ARMS:
        for t in sorted(pre[arm]):
            print(pre[arm][t], flush=True)
    write_oob_table(pre, out_dir)
    fig_oob_overview(problem, params, out_dir)
    return pre


def fetch_dataset() -> None:
    """Download GSE248823 into DATA_DIR: the series matrix and the GPL17586
    annotation table. Files already there are kept."""
    fetch_geo_series(GEO_ACCESSION, SERIES_MATRIX, PLATFORM)


def cmd_fetch_data(args) -> None:
    fetch_dataset()
    print(f"dataset in {DATA_DIR.relative_to(ROOT)}/", flush=True)


def _missing_data_notice(error: Exception) -> str:
    """What the scored path needs and why it could not be fetched."""
    return (
        f"Dataset not found: {SERIES_MATRIX.name} and {PLATFORM.name}\n"
        f"  expected in : {DATA_DIR}\n"
        f"  fetch failed: {error}\n"
        f"  retry with  : simulate demo multi-hallmark fetch-data\n"
        "Running the composite unscored: it will simulate and write "
        "trajectories, but concordance against measured expression is skipped."
    )


def run_unscored(equilibrate: bool, out_dir: Path):
    """The scored run minus the scoring.

    Same problem, same reporters, same overview figure — the measured points
    are simply absent, so the model trajectories are drawn on their own. No
    concordance is reported: with no arms to compare against there is nothing
    to be concordant with.
    """
    problem = build_problem(equilibrate=equilibrate)
    params = problem.initial_params()
    print(f"[unscored] reporters : {len(problem.readouts)}")
    print(f"[unscored] arms      : {list(_ARM_STYLE)}")
    fig_oob_overview(
        problem,
        params,
        out_dir,
        stem="oob_overview",
        title="Out-of-the-box: reporter trajectories (no data)",
    )
    print(f"\nunscored run -> {out_dir.relative_to(ROOT)}/")
    for f in sorted(out_dir.iterdir()):
        print(f"  {f.name}")


def cmd_run(args) -> None:
    # Only when run as a script: under `simulate` the CLI group owns the
    # level the user asked for, and reconfiguring here would override it.
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=logging.WARNING,
            format="%(asctime)s %(name)s: %(message)s",
            datefmt="%H:%M:%S",
        )
        logging.getLogger("hallsim").setLevel(logging.INFO)
    equilibrate = getattr(args, "equilibrate", False)
    fitted = tuple(getattr(args, "fit", ()) or ()) or DEFAULT_FIT
    intensity = getattr(args, "rapa_intensity", None)
    clamp = not getattr(args, "no_clamp", False)
    if not (SERIES_MATRIX.exists() and PLATFORM.exists()):
        try:
            fetch_dataset()
        except OSError as error:
            print(_missing_data_notice(error), flush=True)
            return run_unscored(equilibrate, make_run_dir(RUN_NAME))
    problem = build_problem(
        equilibrate=equilibrate,
        fitted=fitted,
        rapa_intensity=intensity,
        clamp=clamp,
    )
    print(
        f"[run] equilibrate={equilibrate} fit={sorted(problem.fittables)}",
        flush=True,
    )
    init = problem.initial_params()
    out_dir = make_run_dir(RUN_NAME)
    # The reporter guard's verdicts, first and unfiltered: a mapping the
    # guard cannot verify or calls a proxy is a caveat on every number below.
    print(
        "[reporters] "
        + str(problem.reporter_wiring).replace("\n", "\n[reporters] "),
        flush=True,
    )
    print(f"[run] writing to {out_dir.relative_to(ROOT)}/", flush=True)

    # ── out-of-the-box composite (always) ──
    pre = run_oob(problem, init, out_dir)

    if not args.calibrate:
        print(
            f"\nout-of-the-box run -> outputs in {out_dir.relative_to(ROOT)}/",
            flush=True,
        )
        return

    # ── fit ──
    print("[fit] fitting ...", flush=True)
    steps = getattr(args, "steps", None) or 150
    base_lr = getattr(args, "lr", None) or 0.005
    # Cosine-decayed LR: fast descent into the basin, then a small-step tail
    # that doesn't overshoot the narrow valley walls.
    if getattr(args, "cosine", True):
        import optax

        lr = optax.cosine_decay_schedule(base_lr, decay_steps=steps)
        use_plateau = False
    else:
        lr = base_lr
        use_plateau = not getattr(args, "no_plateau", False)
    history = problem.fit(
        steps=steps,
        mode="reverse",
        learning_rate=lr,
        grad_clip=getattr(args, "grad_clip", None),
        reduce_on_plateau=use_plateau,
        plateau_patience=8,
        early_stop_patience=12,
        early_stop_tol=1e-3,  # relative: stop after the loss plateaus <0.1%/step
        verbose=True,
        checkpoint_path=out_dir / "checkpoint.npz",
    )

    print("[fit] calibrated concordance ...", flush=True)
    post = problem.evaluate(history.best_params)

    print(format_table(pre, post, fit_arms=problem.fit_arms))
    print("\nfitted parameters (init -> fit):")
    for k in problem.fittables:
        print(
            f"  {k:<20}{float(init[k]):>12.5g} -> "
            f"{float(history.best_params[k]):>12.5g}"
        )
    if history.identifiability is not None:
        print(f"\n{history.identifiability}")
        (out_dir / "identifiability.txt").write_text(
            f"{history.identifiability}\n", encoding="utf-8"
        )

    # ── post-fit figures (before/after + what changed inside) ──
    print("[fit] post-fit figures ...", flush=True)
    write_concordance_table(pre, post, out_dir)
    write_reporter_table(pre, post, out_dir)
    plot_history(problem, history, out_dir / "training_history.png")
    save_outputs(problem, str(out_dir), history)
    # The paper's two panels first, on the fit just written so they never
    # lag behind the checkpoint; the diagnostics under debug/.
    from demos.multi_hallmark_figures import (
        fig_concordance,
        fig_state_arms,
        fig_temporal,
        fig_temporal_compare,
        use_run,
    )

    # This run's own directory, not `latest`: another run may have moved
    # the symlink since this one started.
    use_run(out_dir)
    fig_state_arms(args)
    fig_temporal_compare(args)
    fig_concordance(args)
    fig_temporal(args)
    fig_constituents(problem, init, history.best_params, out_dir / "debug")

    print(
        f"\nbest loss {history.best_loss:.4g} over {len(history.losses)} "
        f"epochs -> outputs in {out_dir.relative_to(ROOT)}/"
    )


# ── baseline: uncalibrated composite at the three arms ───────────────────
_ARMS_3 = [(0.0, 0.0, "ctrl"), (1.0, 0.0, "DDIS"), (1.0, -1.0, "DDIS+rapa")]


def _arm_variant(base, gi, dns):
    """The composite at one arm's hallmark severities."""
    hallmarks = {"Genomic Instability": gi}
    if dns != 0.0:
        hallmarks["Deregulated Nutrient Sensing"] = dns
    return with_handles(base, hallmarks, registry=HALLMARK_REGISTRY)


def cmd_score(args) -> None:
    """Re-score a saved fit under changed conditions, without refitting.

    The fitted parameters are a property of the fit arm; the rapamycin
    intensity, the reporters and the figures are not. Refitting to change one
    of those spends ten minutes to recompute a vector that cannot move — the
    etoposide arm's severity multiplies the intensity by zero, so the loss is
    blind to it. This loads ``--run``'s checkpoint, scores both arms at the
    conditions given, and writes the tables and figures beside it.
    """
    from demos.multi_hallmark_figures import (
        fig_concordance,
        fig_state_arms,
        fig_temporal,
        fig_temporal_compare,
        use_run,
    )

    default = ROOT / "outputs" / RUN_NAME / "latest"
    run_dir = Path(getattr(args, "run", None) or default).resolve()
    ckpt = run_dir / "checkpoint.npz"
    if not ckpt.exists():
        raise SystemExit(
            f"no checkpoint at {ckpt}. Point --run at a calibrate run, or "
            f"run `simulate demo multi-hallmark calibrate` first."
        )
    saved = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    fitted = tuple(saved["params"])
    intensity = getattr(args, "rapa_intensity", None)
    problem = build_problem(
        equilibrate=getattr(args, "equilibrate", False),
        fitted=fitted,
        rapa_intensity=intensity,
    )
    params, meta = load_checkpoint(ckpt)
    params = {k: jnp.asarray(v) for k, v in params.items()}
    print(
        f"[score] {run_dir.name}: {sorted(fitted)} at "
        f"rapamycin intensity "
        f"{RAPA_INTENSITY if intensity is None else intensity}",
        flush=True,
    )
    # A rescore never overwrites the run it reads: it gets a directory
    # named for its conditions, with the checkpoint and summary copied in
    # so the figure script finds the fit there.
    import shutil

    tag = "default" if intensity is None else f"{intensity:g}"
    out_dir = run_dir / f"score_rapa{tag}"
    out_dir.mkdir(exist_ok=True)
    for name in ("checkpoint.npz", "summary.json", "config.json"):
        if (run_dir / name).exists():
            shutil.copy2(run_dir / name, out_dir / name)
    pre = run_oob(problem, problem.initial_params(), out_dir)
    post = problem.evaluate(params)
    print(format_table(pre, post, fit_arms=problem.fit_arms))
    write_concordance_table(pre, post, out_dir)
    write_reporter_table(pre, post, out_dir)
    (out_dir / "score_conditions.json").write_text(
        json.dumps(
            {
                "checkpoint": ckpt.name,
                "fitted": list(fitted),
                "rapa_intensity": (
                    RAPA_INTENSITY if intensity is None else intensity
                ),
                "equilibrate": bool(getattr(args, "equilibrate", False)),
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    use_run(out_dir)
    fig_state_arms(args)
    fig_temporal_compare(args)
    fig_concordance(args)
    fig_temporal(args)
    print(f"\nre-scored -> {out_dir.relative_to(ROOT)}/", flush=True)


def cmd_sweep(args) -> None:
    """Two-hallmark severity sweep — readouts gene-reporter validation uses.

    Every arm is one point of a single batched run: the severities become
    per-member parameter rows through ``points_from_variants``, so the whole
    sweep is one trace and one solve. Looping ``Scheduler.run`` over the arms
    gives the same numbers and pays for each separately.
    """
    base = build_multi_hallmark_composite()
    keys = [
        "dp14/DNA_damage",
        "dp14/CDKN1A",
        "dp14/mTORC1_pS2448",
        "dp14/ROS",
        "dp14/Mitophagy",
        "gz06/x",
    ]
    points = points_from_variants(
        base, [_arm_variant(base, gi, dns) for gi, dns, _ in _ARMS_3]
    )
    swept = Scheduler().sweep(
        base, points, t_span=(0.0, 50.0), macro_dt=5.0, save_dt=5.0
    )
    hdr = f"{'GI':>5} {'DNS':>5} | " + " ".join(
        f"{k.split('/')[-1]:>14}" for k in keys
    )
    print(
        f"Severity sweep - multi_hallmark composite, "
        f"{swept.n_points} arms in one batched run\n{hdr}"
    )
    print("-" * len(hdr))
    ends = {k: swept.path(k)[:, -1] for k in keys}
    for n, (gi, dns, label) in enumerate(_ARMS_3):
        print(
            f"{gi:>5.2f} {dns:>5.2f} | "
            + " ".join(f"{float(ends[k][n]):>14.4g}" for k in keys)
            + f"  # {label}"
        )


def cmd_screen(args) -> None:
    """Screen every parameter of the composite for fittability against the
    fit arm: which ones the data constrain together, at what precision, and
    why each of the rest is dropped. The pool is every scalar constant of
    every imported model and every scalar parameter of every coupling edge;
    the dosing sources define the experiment and are not candidates. The
    noise scale is measured from the latest fit's residuals when there is
    one, else from the published point."""
    from hallsim.identifiability import residual_scale, choose_fittable
    from hallsim.models.forcing import PulseSource, StepSource

    problem = build_problem(
        rapa_intensity=getattr(args, "rapa_intensity", None)
    )
    base = problem.composite
    pool = [
        item
        for item in base.calibration_targets()
        if not isinstance(
            base.processes[item.process_name], (PulseSource, StepSource)
        )
    ]
    if getattr(args, "pool", "all") == "declared":
        # The demo's own candidate set: every parameter it declares on the
        # routes from the intervention handles to the reporters, screened
        # with nothing forced, so the fitted set is what survives.
        declared = {(r.process_name, r.field) for r in problem.params.values()}
        pool = [i for i in pool if (i.process_name, i.field) in declared]
    sigma = None
    latest = ROOT / "outputs" / RUN_NAME / "latest"
    if (latest / "checkpoint.npz").exists():
        saved = json.loads(
            (latest / "summary.json").read_text(encoding="utf-8")
        )
        fitted = tuple(saved["params"])
        params, _ = load_checkpoint(latest / "checkpoint.npz")
        sigma = residual_scale(
            build_problem(fitted=fitted),
            {k: jnp.asarray(v) for k, v in params.items()},
        )
    print(
        f"[screen] {len(pool)} {getattr(args, 'pool', 'all')} candidates over "
        f"{', '.join(sorted({item.process_name for item in pool}))}; "
        f"σ {'measured from the latest fit' if sigma else 'at the published point'}",
        flush=True,
    )
    # The pool is addressed ``process.key``; a declared name from the fitted
    # set is translated to its address so the two ways of naming a
    # parameter meet.
    declared = problem.params

    def address(name: str) -> str:
        ref = declared.get(name)
        if ref is None:
            return name
        return f"{ref.process_name}.{ref.field.removeprefix('parameters.')}"

    keep = tuple(address(n) for n in (getattr(args, "fit", ()) or ()))
    if keep:
        print(
            f"[screen] keeping {list(keep)} and adding what the data still determine",
            flush=True,
        )
    print(
        choose_fittable(problem, pool, sigma=sigma, must_keep=keep), flush=True
    )


def cmd_export(args) -> None:
    """Write the calibrated composite as SBML, one document per arm, beside
    a saved fit: the object a model repository deposits and any SBML
    simulator runs. Time is in days; the fitted parameters are the run's."""
    from hallsim.sbml_export import composite_to_sbml

    default = ROOT / "outputs" / RUN_NAME / "latest"
    run_dir = Path(getattr(args, "run", None) or default).resolve()
    ckpt = run_dir / "checkpoint.npz"
    if not ckpt.exists():
        raise SystemExit(
            f"no checkpoint at {ckpt}. Point --run at a calibrate run, or "
            f"run `simulate demo multi-hallmark calibrate` first."
        )
    saved = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    fitted = tuple(saved["params"])
    intensity = getattr(args, "rapa_intensity", None)
    problem = build_problem(
        fitted=fitted, rapa_intensity=intensity, clamp=False
    )
    params, _ = load_checkpoint(ckpt)
    params = {k: jnp.asarray(v) for k, v in params.items()}
    substituted = problem._substitute(problem.composite.processes, params)
    registry = problem._registry(params)
    out = run_dir / "sbml"
    out.mkdir(exist_ok=True)

    values = ", ".join(
        f"{name} = {float(v):.4g}" for name, v in sorted(params.items())
    )
    fitted_desc = ", ".join(
        f"{name}: {ref.process_name} {ref.field.removeprefix('parameters.')}"
        for name, ref in sorted(problem.params.items())
    )
    readme = [
        f"# Multi-hallmark composite, calibrated - run {run_dir.name}",
        "",
        "One SBML Level 3 Version 2 document per experimental arm, exported",
        "from hallsim with the run's fitted parameters. Time is in days;",
        "species are amounts in one unit compartment. Any SBML simulator",
        "(libRoadRunner, COPASI) solves each document as it is; a run to",
        "day 14 reproduces the species levels of the paper's Figure 2A.",
        "",
        "| document | arm | hallmark severities |",
        "|---|---|---|",
    ]
    for cond_name, cond in problem.conditions.items():
        comp = problem._condition_composite(
            substituted, cond, registry=registry
        )
        sev = ", ".join(f"{h} {s:g}" for h, s in cond.handles.items())
        notes = (
            "hallsim multi-hallmark composite: Dalle Pezze 2014 "
            "(BIOMD0000000582), Geva-Zatorsky 2006 (BIOMD0000000157) and "
            "Proctor 2007 (BIOMD0000000105) joined by four coupling edges, "
            f"in the {cond_name} arm (hallmark severities: {sev or 'none'}). "
            "Time is in days.\n\n"
            f"Calibrated against GSE248823; fitted parameters ({fitted_desc}): "
            f"{values}. Every other parameter is the deposit's own."
        )
        xml = composite_to_sbml(
            comp,
            model_id=f"multi_hallmark_{cond_name}",
            name=f"Multi-hallmark composite, {cond_name} arm",
            notes=notes,
        )
        path = out / f"multi_hallmark_{cond_name}.xml"
        path.write_text(xml, encoding="utf-8")
        readme.append(f"| `{path.name}` | {cond_name} | {sev or 'none'} |")
        print(f"wrote sbml/{path.name}", flush=True)
    readme += [
        "",
        f"Fitted parameters ({fitted_desc}): {values}.",
        "",
        "Source: https://github.com/BabaJaguska/hallsim - "
        "`simulate demo multi-hallmark export --run <run>`.",
    ]
    (out / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")
    print(f"wrote sbml/README.md -> {out}", flush=True)


_COMMANDS = {
    "run": cmd_run,
    "score": cmd_score,
    "screen": cmd_screen,
    "sweep": cmd_sweep,
    "export": cmd_export,
    "fetch-data": cmd_fetch_data,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", nargs="?", default="run", choices=_COMMANDS)
    ap.add_argument(
        "--calibrate",
        action="store_true",
        help="after the out-of-the-box run, fit the mechanism parameters and "
        "write the calibrated figures (default: out-of-the-box only)",
    )
    ap.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Adam learning rate / cosine start (default 0.005)",
    )
    ap.add_argument(
        "--steps", type=int, default=None, help="fit steps (default 150)"
    )
    ap.add_argument(
        "--no-cosine",
        action="store_false",
        dest="cosine",
        help="use constant LR + reduce-on-plateau instead of cosine decay "
        "(cosine is the default)",
    )
    ap.add_argument(
        "--grad-clip",
        type=float,
        default=None,
        dest="grad_clip",
        help="clip gradient global-norm to this value",
    )
    ap.add_argument(
        "--no-plateau",
        action="store_true",
        dest="no_plateau",
        help="disable reduce-on-plateau LR schedule",
    )
    ap.add_argument(
        "--equilibrate",
        action="store_true",
        help="Newton-solve the whole composite to a fixed point and share it "
        "as t=0. Off by default: this composite is mixed, and DP14 senescence "
        "is progressive with no healthy fixed point to solve for",
    )
    ap.add_argument(
        "--pool",
        choices=("all", "declared"),
        default="all",
        help="screen: every calibratable parameter of the composite, or "
        "only the demo's declared candidate set",
    )
    ap.add_argument(
        "--no-clamp",
        action="store_true",
        dest="no_clamp",
        help="let Mdm2 degradation leave the treated arm's oscillatory "
        "window (default: boxed inside it)",
    )
    args = ap.parse_args()
    _COMMANDS[args.command](args)


if __name__ == "__main__":
    main()
