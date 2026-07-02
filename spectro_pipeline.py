"""
spectro_pipeline.py
-------------------
Analysis backend for lipid-precursor turbidity QC spectra.

Pure functions only (no Streamlit) so the logic can be unit-tested and reused.

Data contract (matches spectro.m CSV exports):
  abs CSV : Wavelength_nm, Absorbance
  int CSV : Wavelength_nm, Dark_counts, Reference_counts, Sample_counts

Core method (established with Steven):
  - The signal is scattering-dominated turbidity, not molecular absorbance.
  - Intensity plot = VALIDITY GATE only (is Sample above the dark floor?).
  - Absorbance plot = the only place slope/shape are real sample physics.
  - Metric = wavelength exponent n, slope of log(A) vs log(lambda),
    fit on the red side (~500-800 nm) where the power law holds.
  - Pipeline order: smooth FIRST, then normalize (normalize is for viewing;
    n is scale-invariant so it doesn't change the number).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter


# --------------------------------------------------------------------------
# Loading & pairing
# --------------------------------------------------------------------------

def _clean_label(filename: str) -> str:
    """Derive a batch label from a filename by stripping abs/int tokens & ext."""
    stem = re.sub(r"\.csv$", "", filename, flags=re.I)
    # remove abs/int tokens even when glued to underscores/digits (_-_abs, _abs, -abs)
    # lookarounds treat only letters as adjacency, so '_' and digits don't block the match
    stem = re.sub(r"(?i)(?<![a-z])(abs|absorbance|int|intensity)(?![a-z])", "", stem)
    stem = re.sub(r"[-_ ]+$", "", stem)      # trailing separators
    stem = re.sub(r"^[-_ ]+", "", stem)      # leading separators
    return stem if stem else filename


def _pair_key(filename: str) -> str:
    """Key used to match an abs file to its int file (label, lowercased)."""
    return _clean_label(filename).lower()


def load_abs(file, filename: str) -> pd.DataFrame:
    df = pd.read_csv(file)
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns={df.columns[0]: "wl", df.columns[1]: "A"})
    return df[["wl", "A"]].dropna(subset=["wl"]).sort_values("wl").reset_index(drop=True)


def load_int(file, filename: str) -> pd.DataFrame:
    df = pd.read_csv(file)
    df.columns = [c.strip() for c in df.columns]
    ren = {df.columns[0]: "wl", df.columns[1]: "dark",
           df.columns[2]: "ref", df.columns[3]: "sample"}
    df = df.rename(columns=ren)
    return df[["wl", "dark", "ref", "sample"]].dropna(subset=["wl"]).sort_values("wl").reset_index(drop=True)


# --------------------------------------------------------------------------
# Batch container
# --------------------------------------------------------------------------

@dataclass
class Batch:
    label: str
    abs_df: pd.DataFrame | None = None            # wl, A
    int_df: pd.DataFrame | None = None            # wl, dark, ref, sample
    color: str = "#3b82f6"

    @property
    def has_abs(self) -> bool:
        return self.abs_df is not None and len(self.abs_df) > 0

    @property
    def has_int(self) -> bool:
        return self.int_df is not None and len(self.int_df) > 0


def pair_batches(abs_files, int_files) -> list[Batch]:
    """
    abs_files / int_files: list of (file_obj, filename) tuples.
    Pairs by cleaned label; abs is required, int is optional.
    """
    int_map = {_pair_key(fn): (f, fn) for f, fn in int_files}
    batches: list[Batch] = []
    for f, fn in abs_files:
        key = _pair_key(fn)
        b = Batch(label=_clean_label(fn), abs_df=load_abs(f, fn))
        if key in int_map:
            i_f, i_fn = int_map[key]
            b.int_df = load_int(i_f, i_fn)
        batches.append(b)
    return batches


# --------------------------------------------------------------------------
# Smoothing (Savitzky-Golay, primary smoother)
# --------------------------------------------------------------------------

def sg_smooth(y: np.ndarray, window: int = 51, polyorder: int = 3) -> np.ndarray:
    y = np.asarray(y, float)
    if len(y) < 5:
        return y
    window = int(window)
    if window % 2 == 0:
        window += 1
    window = max(polyorder + 2 + (1 - (polyorder) % 2), window)  # keep > polyorder
    window = min(window, len(y) - (1 - len(y) % 2))              # not longer than data
    if window <= polyorder:
        return y
    return savgol_filter(y, window_length=window, polyorder=polyorder)


# --------------------------------------------------------------------------
# Validity gate (from the intensity plot)
# --------------------------------------------------------------------------

def transmittance(int_df: pd.DataFrame) -> np.ndarray:
    denom = (int_df["ref"] - int_df["dark"]).to_numpy()
    denom[denom == 0] = np.nan
    return (int_df["sample"] - int_df["dark"]).to_numpy() / denom


def validity_mask(int_df: pd.DataFrame,
                  min_counts_above_dark: float = 150.0,
                  sat_frac: float = 0.98) -> np.ndarray:
    """
    True where the absorbance is trustworthy:
      - Sample sits comfortably above the dark floor (real photons), AND
      - not saturating toward the reference level.
    The blue photon-starved region and opaque samples fail the first test.
    """
    signal = (int_df["sample"] - int_df["dark"]).to_numpy()
    ref_sig = (int_df["ref"] - int_df["dark"]).to_numpy()
    above_floor = signal >= min_counts_above_dark
    not_sat = signal <= sat_frac * np.nanmax(ref_sig)
    return above_floor & not_sat


def valid_window(int_df: pd.DataFrame, **kw) -> tuple[float, float] | None:
    """Contiguous trustworthy wavelength band (largest run of valid points)."""
    m = validity_mask(int_df, **kw)
    wl = int_df["wl"].to_numpy()
    if not m.any():
        return None
    # longest True run
    idx = np.where(m)[0]
    splits = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
    best = max(splits, key=len)
    return float(wl[best[0]]), float(wl[best[-1]])


# --------------------------------------------------------------------------
# Wavelength-exponent fit  (n = -slope of log A vs log lambda)
# --------------------------------------------------------------------------

@dataclass
class ExponentFit:
    n: float = np.nan            # wavelength exponent (positive = decaying)
    r2: float = np.nan
    lo: float = np.nan
    hi: float = np.nan
    npts: int = 0
    logx: np.ndarray = field(default_factory=lambda: np.array([]))
    logy: np.ndarray = field(default_factory=lambda: np.array([]))
    fit_logy: np.ndarray = field(default_factory=lambda: np.array([]))


def fit_wavelength_exponent(wl: np.ndarray, A: np.ndarray,
                            lo: float = 500.0, hi: float = 800.0) -> ExponentFit:
    """
    Fit log10(A) = c - n*log10(wl) on [lo, hi].
    Requires A > 0 (scattering region). Returns n = |slope|, R^2, and the
    log-log traces for plotting.
    """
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


def absorbance_at(wl: np.ndarray, A: np.ndarray, target: float = 600.0) -> float:
    """Absorbance at a reference wavelength (relative turbidity magnitude)."""
    wl = np.asarray(wl, float)
    i = int(np.abs(wl - target).argmin())
    return float(A[i])


# --------------------------------------------------------------------------
# Viewing transforms (applied AFTER smoothing)
# --------------------------------------------------------------------------

def normalize_anchor(wl: np.ndarray, A: np.ndarray, anchor: float = 700.0) -> np.ndarray:
    """Divide by value at an anchor wavelength so curves overlay for slope eyeballing."""
    a0 = absorbance_at(wl, A, anchor)
    if a0 == 0 or not np.isfinite(a0):
        return A
    return np.asarray(A, float) / a0
