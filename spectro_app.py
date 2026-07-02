"""
spectro_app.py  —  single-file build
------------------------------------
Streamlit app for lipid-precursor turbidity QC spectra.

Run locally:
    conda activate qus
    pip install streamlit plotly scipy pandas numpy
    streamlit run spectro_app.py

Upload one or more abs CSVs and (optionally) their matching int CSVs.
Files pair automatically by name (…_abs.csv  <->  …_int.csv).

Method:
  1. Intensity plot  -> VALIDITY GATE (is Sample above the dark floor?)
  2. Absorbance      -> raw + Savitzky-Golay smoothed, overlaid across batches
  3. log(A) vs log(lambda) -> wavelength-exponent fit on the red side (500-800 nm)
  4. Summary table   -> n, R^2, A@ref, valid window per batch
Signal is scattering (turbidity), not molecular absorbance. Slope of
log(A) vs log(lambda) is the dispersion fingerprint. Smooth FIRST, then
normalize (normalize is for viewing only; n is scale-invariant).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.signal import savgol_filter

# ==========================================================================
# ANALYSIS  (formerly spectro_pipeline.py)
# ==========================================================================

def _clean_label(filename: str) -> str:
    """Derive a batch label from a filename by stripping abs/int tokens & ext."""
    stem = re.sub(r"\.csv$", "", filename, flags=re.I)
    # remove abs/int tokens even when glued to underscores/digits (_-_abs, _abs)
    stem = re.sub(r"(?i)(?<![a-z])(abs|absorbance|int|intensity)(?![a-z])", "", stem)
    stem = re.sub(r"[-_ ]+$", "", stem)
    stem = re.sub(r"^[-_ ]+", "", stem)
    return stem if stem else filename


def _pair_key(filename: str) -> str:
    return _clean_label(filename).lower()


def load_abs(file) -> pd.DataFrame:
    df = pd.read_csv(file)
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns={df.columns[0]: "wl", df.columns[1]: "A"})
    df = df[["wl", "A"]].copy()
    df["A"] = pd.to_numeric(df["A"], errors="coerce")
    # ±Inf (sample at the dark floor) -> NaN so smoothing/plotting stay finite-safe
    df["A"] = df["A"].replace([np.inf, -np.inf], np.nan)
    return df.dropna(subset=["wl"]).sort_values("wl").reset_index(drop=True)


def load_int(file) -> pd.DataFrame:
    df = pd.read_csv(file)
    df.columns = [c.strip() for c in df.columns]
    ren = {df.columns[0]: "wl", df.columns[1]: "dark",
           df.columns[2]: "ref", df.columns[3]: "sample"}
    df = df.rename(columns=ren)
    return df[["wl", "dark", "ref", "sample"]].dropna(subset=["wl"]).sort_values("wl").reset_index(drop=True)


@dataclass
class Batch:
    label: str
    abs_df: pd.DataFrame | None = None
    int_df: pd.DataFrame | None = None
    color: str = "#3b82f6"

    @property
    def has_abs(self) -> bool:
        return self.abs_df is not None and len(self.abs_df) > 0

    @property
    def has_int(self) -> bool:
        return self.int_df is not None and len(self.int_df) > 0


def pair_batches(abs_files, int_files) -> list[Batch]:
    """abs_files / int_files: list of (file_obj, filename). abs required, int optional."""
    int_map = {_pair_key(fn): f for f, fn in int_files}
    batches: list[Batch] = []
    for f, fn in abs_files:
        b = Batch(label=_clean_label(fn), abs_df=load_abs(f))
        key = _pair_key(fn)
        if key in int_map:
            b.int_df = load_int(int_map[key])
        batches.append(b)
    return batches


def sg_smooth(y: np.ndarray, window: int = 51, polyorder: int = 3) -> np.ndarray:
    y = np.asarray(y, float).copy()
    y[~np.isfinite(y)] = np.nan          # coerce any ±inf to NaN
    n = len(y)
    if n < 5:
        return y
    finite = np.isfinite(y)
    if finite.sum() < 5:
        return y                          # nothing to smooth
    # savgol can't handle NaN -> interpolate gaps on a finite copy, smooth, then
    # restore NaN where there was no real data so invalid regions show as gaps
    y_work = y.copy()
    if not finite.all():
        idx = np.arange(n)
        y_work[~finite] = np.interp(idx[~finite], idx[finite], y[finite])
    window = int(window)
    if window % 2 == 0:
        window += 1
    window = min(window, n - (1 - n % 2))
    if window <= polyorder:
        out = y_work
    else:
        out = savgol_filter(y_work, window_length=window, polyorder=polyorder)
    out = np.asarray(out, float)
    out[~finite] = np.nan
    return out


def transmittance(int_df: pd.DataFrame) -> np.ndarray:
    denom = np.array((int_df["ref"] - int_df["dark"]).to_numpy(), dtype=float, copy=True)
    denom[denom == 0] = np.nan
    numer = np.array((int_df["sample"] - int_df["dark"]).to_numpy(), dtype=float, copy=True)
    return numer / denom


def validity_mask(int_df, min_counts_above_dark=150.0, sat_frac=0.98) -> np.ndarray:
    signal = (int_df["sample"] - int_df["dark"]).to_numpy()
    ref_sig = (int_df["ref"] - int_df["dark"]).to_numpy()
    above_floor = signal >= min_counts_above_dark
    not_sat = signal <= sat_frac * np.nanmax(ref_sig)
    return above_floor & not_sat


def valid_window(int_df, **kw):
    m = validity_mask(int_df, **kw)
    wl = int_df["wl"].to_numpy()
    if not m.any():
        return None
    idx = np.where(m)[0]
    splits = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
    best = max(splits, key=len)
    return float(wl[best[0]]), float(wl[best[-1]])


@dataclass
class ExponentFit:
    n: float = np.nan
    r2: float = np.nan
    lo: float = np.nan
    hi: float = np.nan
    npts: int = 0
    logx: np.ndarray = field(default_factory=lambda: np.array([]))
    logy: np.ndarray = field(default_factory=lambda: np.array([]))
    fit_logy: np.ndarray = field(default_factory=lambda: np.array([]))


def fit_wavelength_exponent(wl, A, lo=500.0, hi=800.0) -> ExponentFit:
    """Fit log10(A) = c - n*log10(wl) on [lo, hi]; returns n=|slope|, R^2, log traces."""
    wl = np.asarray(wl, float)
    A = np.asarray(A, float)
    m = (wl >= lo) & (wl <= hi) & np.isfinite(A) & (A > 0)
    if m.sum() < 5:
        return ExponentFit(lo=lo, hi=hi, npts=int(m.sum()))
    lx = np.log10(wl[m])
    ly = np.log10(A[m])
    slope, intercept = np.polyfit(lx, ly, 1)
    fit_ly = slope * lx + intercept
    ss_res = np.sum((ly - fit_ly) ** 2)
    ss_tot = np.sum((ly - ly.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return ExponentFit(n=-slope, r2=r2, lo=lo, hi=hi, npts=int(m.sum()),
                       logx=lx, logy=ly, fit_logy=fit_ly)


def absorbance_at(wl, A, target=600.0) -> float:
    wl = np.asarray(wl, float)
    A = np.asarray(A, float)
    i = int(np.abs(wl - target).argmin())
    if np.isfinite(A[i]):
        return float(A[i])
    # nearest finite sample if the exact target landed on a gap
    finite = np.where(np.isfinite(A))[0]
    if finite.size == 0:
        return float("nan")
    j = finite[np.abs(finite - i).argmin()]
    return float(A[j])


def normalize_anchor(wl, A, anchor=700.0) -> np.ndarray:
    a0 = absorbance_at(wl, A, anchor)
    if a0 == 0 or not np.isfinite(a0):
        return A
    return np.asarray(A, float) / a0


def local_exponent(wl, A, win_nm=60.0, stride=10):
    """
    Rolling wavelength exponent: fit log-log slope in a sliding window so you can
    see WHERE the spectrum is a clean power law (stable n, high R^2) versus where
    it isn't (the blue Mie hump / noise). Returns a DataFrame.
    """
    wl = np.asarray(wl, float)
    A = np.asarray(A, float)
    n = len(wl)
    if n < 10:
        return pd.DataFrame(columns=["wavelength_nm", "n_local", "r2_local", "npts"])
    dwl = np.median(np.diff(wl))
    half = max(3, int((win_nm / 2) / max(dwl, 1e-9)))
    rows = []
    for c in range(half, n - half, max(1, int(stride))):
        sl = slice(c - half, c + half + 1)
        w, a = wl[sl], A[sl]
        m = np.isfinite(a) & (a > 0)
        if m.sum() < 5:
            rows.append((wl[c], np.nan, np.nan, int(m.sum())))
            continue
        lx, ly = np.log10(w[m]), np.log10(a[m])
        s, b = np.polyfit(lx, ly, 1)
        fit = s * lx + b
        ss_res = np.sum((ly - fit) ** 2)
        ss_tot = np.sum((ly - ly.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
        rows.append((wl[c], -s, r2, int(m.sum())))
    return pd.DataFrame(rows, columns=["wavelength_nm", "n_local", "r2_local", "npts"])


def build_spectra_long(results, fit_lo, fit_hi, min_counts):
    """Tidy long absorbance table with the raw signal + validity flags for auditing."""
    frames = []
    for r in results:
        b, wl = r["b"], r["wl"]
        df = pd.DataFrame({
            "batch": b.label,
            "wavelength_nm": wl,
            "A_raw": r["A"],
            "A_smoothed": r["A_sm"],
            "in_fit_window": (wl >= fit_lo) & (wl <= fit_hi),
        })
        df["k"] = np.round(wl, 3)
        if b.has_int:
            idf = b.int_df.copy()
            idf["transmittance"] = transmittance(idf)
            idf["valid"] = validity_mask(idf, min_counts_above_dark=min_counts)
            idf["k"] = np.round(idf["wl"].to_numpy(), 3)
            idf = idf.drop_duplicates("k")
            df = df.merge(
                idf[["k", "dark", "ref", "sample", "transmittance", "valid"]],
                on="k", how="left").rename(columns={
                    "dark": "dark_counts", "ref": "ref_counts", "sample": "sample_counts"})
        else:
            for col in ["dark_counts", "ref_counts", "sample_counts", "transmittance", "valid"]:
                df[col] = np.nan
        frames.append(df.drop(columns="k"))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def build_loglog_long(results):
    """Per-point log-log fit data (fit window only) with residuals for QC."""
    frames = []
    for r in results:
        f = r["fit"]
        if f.npts >= 5:
            frames.append(pd.DataFrame({
                "batch": r["b"].label,
                "wavelength_nm": 10 ** f.logx,
                "log10_wl": f.logx,
                "log10_A": f.logy,
                "log10_A_fit": f.fit_logy,
                "residual": f.logy - f.fit_logy,
            }))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def build_local_exponent_long(results, win_nm=60.0, stride=10):
    frames = []
    for r in results:
        d = local_exponent(r["wl"], r["A_sm"], win_nm=win_nm, stride=stride)
        if len(d):
            d.insert(0, "batch", r["b"].label)
            frames.append(d)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# ==========================================================================
# UI
# ==========================================================================

st.set_page_config(page_title="Lipid Turbidity QC", layout="wide")

PALETTE = ["#3b82f6", "#ef4444", "#10b981", "#f59e0b", "#8b5cf6",
           "#ec4899", "#14b8a6", "#f97316", "#6366f1", "#84cc16"]

st.title("Lipid Precursor Turbidity QC")
st.caption(
    "Turbidity (scattering) spectroscopy for lipid dispersions. "
    "Signal is light scattering, not molecular absorbance — the slope of "
    "log(A) vs log(λ) is the dispersion fingerprint."
)

with st.sidebar:
    st.header("Controls")

    st.subheader("Smoothing (Savitzky–Golay)")
    sg_window = st.slider("Window (points)", 5, 201, 51, step=2,
                          help="~0.2 nm/point, so 51 pts ≈ 10 nm.")
    sg_poly = st.slider("Polynomial order", 1, 5, 3)
    show_raw = st.checkbox("Show raw (faint) behind smoothed", value=True)

    st.subheader("Wavelength-exponent fit")
    fit_lo, fit_hi = st.slider(
        "Fit window (nm)", 350, 1000, (500, 800), step=10,
        help="Fit the power law on the red side where it holds. "
             "Below ~480 nm the curve isn't a power law (Mie hump + noise).")
    ref_wl = st.number_input("Reference λ for A readout (nm)", 400, 1000, 600, step=10)
    loc_win = st.slider("Local-exponent window (nm)", 20, 200, 60, step=10,
                        help="Window for the rolling exponent export — shows where "
                             "the power law actually holds.")

    st.subheader("Validity gate")
    min_counts = st.slider("Min counts above dark", 0, 1000, 150, step=10,
                           help="Absorbance is only trustworthy where Sample "
                                "sits this far above the dark floor.")
    grey_invalid = st.checkbox("Grey out invalid regions", value=True)

    st.subheader("View")
    view = st.radio("Absorbance view", ["Raw", "Normalized (anchor)", "Log-log"],
                    index=0)
    anchor_wl = st.number_input("Normalize anchor λ (nm)", 400, 1000, 700, step=10,
                                disabled=(view != "Normalized (anchor)"))

c1, c2 = st.columns(2)
with c1:
    abs_uploads = st.file_uploader("Absorbance CSV(s)  —  Wavelength, Absorbance",
                                   type="csv", accept_multiple_files=True, key="abs")
with c2:
    int_uploads = st.file_uploader("Intensity CSV(s)  —  Wavelength, Dark, Reference, Sample",
                                   type="csv", accept_multiple_files=True, key="int")

if not abs_uploads:
    st.info("Upload at least one absorbance CSV to begin. "
            "Matching intensity CSVs (same name with `int`) enable the validity gate.")
    st.stop()

abs_files = [(f, f.name) for f in abs_uploads]
int_files = [(f, f.name) for f in (int_uploads or [])]
batches = pair_batches(abs_files, int_files)
for i, b in enumerate(batches):
    b.color = PALETTE[i % len(PALETTE)]

results = []
for b in batches:
    wl = b.abs_df["wl"].to_numpy()
    A = b.abs_df["A"].to_numpy()
    A_sm = sg_smooth(A, sg_window, sg_poly)
    fit = fit_wavelength_exponent(wl, A_sm, fit_lo, fit_hi)
    vw = valid_window(b.int_df, min_counts_above_dark=min_counts) if b.has_int else None
    results.append(dict(b=b, wl=wl, A=A, A_sm=A_sm, fit=fit, vw=vw,
                        Aref=absorbance_at(wl, A_sm, ref_wl)))

# ---------------------------------------------------------------- 1. validity
st.header("1 · Validity gate (intensity)")
st.caption("Read the intensity plot only to check the Sample trace is above the "
           "dark floor. Where Sample ≈ Dark, the absorbance there is noise.")

for r in results:
    b = r["b"]
    with st.expander(f"{b.label}"
                     + ("" if b.has_int else "  —  no intensity file paired"),
                     expanded=(len(results) == 1)):
        if not b.has_int:
            st.warning("No matching intensity CSV — can't run the validity gate for "
                       "this batch. Absorbance fit still runs, but trust it only in "
                       "the red where signal is strong.")
            continue
        idf = b.int_df
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=idf["wl"], y=idf["ref"], name="Reference (I₀)",
                                 line=dict(color="#dc2626", width=1)))
        fig.add_trace(go.Scatter(x=idf["wl"], y=idf["sample"], name="Sample (I)",
                                 line=dict(color="#111827", width=1.4)))
        fig.add_trace(go.Scatter(x=idf["wl"], y=idf["dark"], name="Dark",
                                 line=dict(color="#3b82f6", width=1, dash="dot")))
        if r["vw"]:
            fig.add_vrect(x0=r["vw"][0], x1=r["vw"][1], fillcolor="#10b981",
                          opacity=0.08, line_width=0,
                          annotation_text="valid window", annotation_position="top left")
        fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10),
                          xaxis_title="Wavelength (nm)", yaxis_title="Counts",
                          legend=dict(orientation="h", y=1.02, yanchor="bottom"))
        st.plotly_chart(fig, use_container_width=True)
        if r["vw"]:
            st.success(f"Trustworthy window: **{r['vw'][0]:.0f}–{r['vw'][1]:.0f} nm**")
        else:
            st.error("No trustworthy window — Sample never clears the dark floor. "
                     "Too turbid: dilute and re-run.")

# ---------------------------------------------------------------- 2. absorbance
st.header("2 · Absorbance (turbidity)")
st.caption("Raw + Savitzky–Golay smoothed, overlaid. Slope and shape here are real "
           "sample physics (instrument response is divided out).")

fig = go.Figure()
for r in results:
    b, wl = r["b"], r["wl"]
    y_raw, y_sm = r["A"], r["A_sm"]

    if view == "Normalized (anchor)":
        y_sm = normalize_anchor(wl, y_sm, anchor_wl)
        y_raw = normalize_anchor(wl, y_raw, anchor_wl)
        ytitle = f"A / A({anchor_wl:.0f} nm)"
    else:
        ytitle = "Absorbance"

    logaxes = (view == "Log-log")
    xr = np.log10(wl) if logaxes else wl
    ys = np.log10(np.clip(y_sm, 1e-6, None)) if logaxes else y_sm
    yr = np.log10(np.clip(y_raw, 1e-6, None)) if logaxes else y_raw
    if logaxes:
        ytitle = "log₁₀ A"

    if show_raw:
        fig.add_trace(go.Scatter(x=xr, y=yr, name=f"{b.label} (raw)",
                                 line=dict(color=b.color, width=0.7), opacity=0.35,
                                 showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=xr, y=ys, name=b.label,
                             line=dict(color=b.color, width=2)))

if view != "Log-log":
    fig.add_vrect(x0=fit_lo, x1=fit_hi, line_width=0, fillcolor="#6366f1",
                  opacity=0.06, annotation_text="fit window",
                  annotation_position="top right")
    if grey_invalid:
        for r in results:
            if r["vw"]:
                lo, hi = r["b"].abs_df["wl"].min(), r["b"].abs_df["wl"].max()
                fig.add_vrect(x0=lo, x1=r["vw"][0], line_width=0,
                              fillcolor="#9ca3af", opacity=0.10)
                fig.add_vrect(x0=r["vw"][1], x1=hi, line_width=0,
                              fillcolor="#9ca3af", opacity=0.10)
                break

fig.update_layout(height=460, margin=dict(l=10, r=10, t=10, b=10),
                  xaxis_title=("log₁₀ Wavelength" if view == "Log-log" else "Wavelength (nm)"),
                  yaxis_title=ytitle,
                  legend=dict(orientation="h", y=1.02, yanchor="bottom"))
st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------- 3. fit
st.header("3 · Wavelength-exponent fit")
st.caption(f"log₁₀(A) vs log₁₀(λ) on {fit_lo}–{fit_hi} nm. Slope magnitude = n. "
           "Steeper (n→4) = finer/well-dispersed; flatter (n→2) = larger/aggregated.")

fig = go.Figure()
for r in results:
    fit, b = r["fit"], r["b"]
    if fit.npts >= 5:
        fig.add_trace(go.Scatter(x=fit.logx, y=fit.logy, mode="markers",
                                 name=b.label, marker=dict(color=b.color, size=3),
                                 opacity=0.5))
        fig.add_trace(go.Scatter(x=fit.logx, y=fit.fit_logy, mode="lines",
                                 name=f"{b.label}: n={fit.n:.2f}, R²={fit.r2:.3f}",
                                 line=dict(color=b.color, width=2.5)))
fig.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10),
                  xaxis_title="log₁₀ Wavelength", yaxis_title="log₁₀ Absorbance",
                  legend=dict(orientation="h", y=1.02, yanchor="bottom"))
st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------- 4. summary
st.header("4 · Summary")
rows = []
for r in results:
    fit = r["fit"]
    rows.append({
        "Batch": r["b"].label,
        "n (exponent)": round(fit.n, 2) if np.isfinite(fit.n) else None,
        "R²": round(fit.r2, 3) if np.isfinite(fit.r2) else None,
        f"A@{ref_wl:.0f}nm": round(r["Aref"], 3),
        "Valid window (nm)": (f"{r['vw'][0]:.0f}–{r['vw'][1]:.0f}" if r["vw"] else "—"),
        "Fit pts": fit.npts,
    })
summary = pd.DataFrame(rows)
st.dataframe(summary, use_container_width=True, hide_index=True)

# ---------------------------------------------------------------- 5. exports
st.header("5 · Exports")
st.caption("Everything below is tidy long format (one row per point, `batch` column) "
           "so you can stack batches and analyse in pandas/Excel to decide what to trust.")

spectra_long = build_spectra_long(results, fit_lo, fit_hi, min_counts)
loglog_long = build_loglog_long(results)
local_long = build_local_exponent_long(results, win_nm=loc_win, stride=10)

e1, e2 = st.columns(2)
with e1:
    st.download_button(
        "⬇ Absorbance spectra (long)",
        spectra_long.to_csv(index=False),
        file_name="absorbance_spectra_long.csv", mime="text/csv",
        help="wavelength, raw & smoothed A, dark/ref/sample counts, transmittance, "
             "validity flag, in-fit-window flag — per point, per batch.")
    st.download_button(
        "⬇ Log-log fit points + residuals",
        loglog_long.to_csv(index=False),
        file_name="loglog_fit_points.csv", mime="text/csv",
        help="The exact points the exponent fit used, with fitted value and residual "
             "for each — inspect residual structure to judge fit quality.")
with e2:
    st.download_button(
        "⬇ Summary (n, R², A@ref)",
        summary.to_csv(index=False),
        file_name="turbidity_qc_summary.csv", mime="text/csv")
    st.download_button(
        "⬇ Local exponent vs λ",
        local_long.to_csv(index=False),
        file_name="local_exponent_vs_wavelength.csv", mime="text/csv",
        help="Rolling n(λ) and local R² — shows the band where the spectrum is a "
             "clean power law versus where it breaks down.")

with st.expander("Preview: local exponent n(λ)"):
    if len(local_long):
        figL = go.Figure()
        for r in results:
            sub = local_long[local_long["batch"] == r["b"].label]
            figL.add_trace(go.Scatter(x=sub["wavelength_nm"], y=sub["n_local"],
                                      name=r["b"].label, line=dict(color=r["b"].color, width=1.6)))
        figL.add_hrect(y0=3.5, y1=4.0, fillcolor="#10b981", opacity=0.08, line_width=0,
                       annotation_text="fine/Rayleigh", annotation_position="top left")
        figL.add_hrect(y0=1.8, y1=2.2, fillcolor="#ef4444", opacity=0.08, line_width=0,
                       annotation_text="aggregated/Mie", annotation_position="bottom left")
        figL.add_vrect(x0=fit_lo, x1=fit_hi, fillcolor="#6366f1", opacity=0.06, line_width=0)
        figL.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10),
                           xaxis_title="Wavelength (nm)", yaxis_title="local n",
                           yaxis=dict(range=[0, 5]),
                           legend=dict(orientation="h", y=1.02, yanchor="bottom"))
        st.plotly_chart(figL, use_container_width=True)
        st.caption("Where n(λ) is flat and sits in a sensible band, the power law holds "
                   "and the single fitted n is trustworthy. Swings/low local-R² mark "
                   "regions to exclude from the fit window.")

st.caption("Reminder: n is a relative dispersion ranking against your reference "
           "('golden') batch. Turbidity QC is necessary but not sufficient — pair "
           "with DLS periodically as ground truth.")
