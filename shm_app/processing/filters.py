"""SHM filter parser (.FLF, .FLR, .FLT), FFT pole-zero filter, recursive IIR cascade filter,
Butterworth design, seismometer simulation filters, and true ground amplitude restitution.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import os
import re
from typing import Any, List, Optional, Sequence, Tuple, Union
import warnings
import numpy as np
from scipy import signal

from shm_app.core.config_station import SHMConfig, get_config
from shm_app.core.models import Trace

FILTER_MAGIC = 1357913578

# Standard simulation filters in SHM
STANDARD_SIMULATION_FILTERS = [
    "WWSSN_SP",
    "WWSSN_LP",
    "SRO_LP",
    "KIRNOS",
    "WOODAND",
    "LRSM_SP",
    "LRSM_LP",
    "STANDARD_BP",
    "DISPLACE",
]


@dataclass
class FilterStage:
    """Single stage of an SH filter (.FLF store_id=1, .FLT store_id=2, .FLR store_id=3)."""

    store_id: int  # 1=poles/zeros, 2=tabulated freq, 3=recursive IIR
    norm: float = 1.0
    dt: float = 0.05  # used for store_id=3
    zeros: List[complex] = field(default_factory=list)  # store_id=1 (rad/s)
    poles: List[complex] = field(default_factory=list)  # store_id=1 (rad/s)
    freqs_hz: List[float] = field(default_factory=list)  # store_id=2
    amplitudes: List[float] = field(default_factory=list)  # store_id=2
    phases_deg: List[float] = field(default_factory=list)  # store_id=2
    num_a: List[float] = field(default_factory=list)  # store_id=3 numerator a_0..a_k
    den_b: List[float] = field(default_factory=list)  # store_id=3 denominator b_0..b_l
    sos: List[List[float]] = field(default_factory=list)  # store_id=3 cascaded SOS [[b0,b1,b2,a0,a1,a2], ...]
    comment: str = ""

    def inverted(self) -> "FilterStage":
        """Return the inverse transfer function of this stage (matching '-' prefix in SHM)."""
        if self.store_id == 1:
            return FilterStage(
                store_id=1,
                norm=1.0 / self.norm if self.norm != 0.0 else 1.0,
                zeros=list(self.poles),
                poles=list(self.zeros),
                comment=f"INV({self.comment})",
            )
        if self.store_id == 2:
            inv_ampls = [1.0 / a if a > 1e-30 else 0.0 for a in self.amplitudes]
            inv_phases = [-p for p in self.phases_deg]
            return FilterStage(
                store_id=2,
                norm=1.0 / self.norm if self.norm != 0.0 else 1.0,
                freqs_hz=list(self.freqs_hz),
                amplitudes=inv_ampls,
                phases_deg=inv_phases,
                comment=f"INV({self.comment})",
            )
        if self.store_id == 3:
            inv_sos: List[List[float]] = []
            for row in self.sos:
                b0, b1, b2, a0, a1, a2 = [float(v) for v in row]
                if abs(b0) > 1e-30:
                    inv_sos.append([a0 / b0, a1 / b0, a2 / b0, 1.0, b1 / b0, b2 / b0])
                else:
                    inv_sos.append([a0, a1, a2, b0, b1, b2])
            return FilterStage(
                store_id=3,
                norm=1.0 / self.norm if self.norm != 0.0 else 1.0,
                dt=self.dt,
                num_a=list(self.den_b),
                den_b=list(self.num_a),
                sos=inv_sos,
                comment=f"INV({self.comment})",
            )
        return self


def parse_filter_file(filepath: str, pos: Optional[int] = None) -> List[FilterStage]:
    """Parse an SH .FLF, .FLR, or .FLT filter file into a list of FilterStages."""
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"Filter file not found: {filepath}")

    with open(filepath, "r", encoding="latin-1", errors="ignore") as f:
        raw_lines = [ln.strip() for ln in f]

    # Split into stages by '@'
    stage_chunks: List[List[str]] = []
    cur_chunk: List[str] = []
    for ln in raw_lines:
        if not ln:
            continue
        if ln.startswith("@"):
            if cur_chunk:
                stage_chunks.append(cur_chunk)
                cur_chunk = []
            continue
        cur_chunk.append(ln)
    if cur_chunk:
        stage_chunks.append(cur_chunk)

    stages: List[FilterStage] = []
    for idx, chunk in enumerate(stage_chunks, start=1):
        if pos is not None and idx != pos:
            continue
        stg = _parse_single_stage(chunk)
        if stg is not None:
            stages.append(stg)
    return stages


def _parse_single_stage(lines: List[str]) -> Optional[FilterStage]:
    comments = [ln[1:].strip() for ln in lines if ln.startswith("!")]
    data_lines = [ln for ln in lines if not ln.startswith("!")]
    if len(data_lines) < 2:
        return None

    # Flatten tokens from data_lines
    tokens: List[str] = []
    for ln in data_lines:
        tokens.extend(ln.split())

    if len(tokens) < 2:
        return None

    first_tok = int(tokens[0])
    if first_tok == FILTER_MAGIC:
        store_id = int(tokens[1])
        t_off = 2
    elif first_tok in (1, 2, 3):
        store_id = first_tok
        t_off = 1
    else:
        raise ValueError(f"Invalid filter magic number: {first_tok}")

    comment_str = " | ".join(comments)

    if store_id == 1:
        # Rational s-plane poles & zeros (rad/s)
        norm = float(tokens[t_off])
        n_zeros = int(tokens[t_off + 1])
        idx = t_off + 2
        zeros: List[complex] = []
        for _ in range(n_zeros):
            val_str = tokens[idx]
            idx += 1
            if val_str.startswith("(") and "," in val_str:
                re_s, im_s = val_str.strip("()").split(",", 1)
                zeros.append(complex(float(re_s), float(im_s)))
            else:
                re_v = float(val_str)
                im_v = float(tokens[idx])
                idx += 1
                zeros.append(complex(re_v, im_v))
        n_poles = int(tokens[idx])
        idx += 1
        poles: List[complex] = []
        for _ in range(n_poles):
            val_str = tokens[idx]
            idx += 1
            if val_str.startswith("(") and "," in val_str:
                re_s, im_s = val_str.strip("()").split(",", 1)
                poles.append(complex(float(re_s), float(im_s)))
            else:
                re_v = float(val_str)
                im_v = float(tokens[idx])
                idx += 1
                poles.append(complex(re_v, im_v))
        return FilterStage(
            store_id=1,
            norm=norm,
            zeros=zeros,
            poles=poles,
            comment=comment_str,
        )

    elif store_id == 2:
        # Tabulated frequency response: n_entries, then (freq_hz, ampl, phase_deg)
        n_entries = int(tokens[t_off])
        idx = t_off + 1
        freqs: List[float] = []
        ampls: List[float] = []
        phases: List[float] = []
        for _ in range(n_entries):
            if idx + 2 >= len(tokens):
                break
            freqs.append(float(tokens[idx]))
            ampls.append(float(tokens[idx + 1]))
            phases.append(float(tokens[idx + 2]))
            idx += 3
        return FilterStage(
            store_id=2,
            norm=1.0,
            freqs_hz=freqs,
            amplitudes=ampls,
            phases_deg=phases,
            comment=comment_str,
        )

    elif store_id == 3:
        # Recursive IIR filter: dt, norm, n_a, a_0..a_{n_a-1}, n_b, b_0..b_{n_b-1}
        dt = float(tokens[t_off])
        norm = float(tokens[t_off + 1])
        n_a = int(tokens[t_off + 2])
        idx = t_off + 3
        num_a = [float(tokens[idx + i]) for i in range(n_a)]
        idx += n_a
        n_b = int(tokens[idx]) if idx < len(tokens) else 0
        idx += 1
        den_b = [float(tokens[idx + i]) for i in range(n_b)]
        return FilterStage(
            store_id=3,
            norm=norm,
            dt=dt,
            num_a=num_a,
            den_b=den_b,
            comment=comment_str,
        )

    raise ValueError(f"Unsupported filter store_id: {store_id}")


def evaluate_stage_freq(stage: FilterStage, omega: np.ndarray) -> np.ndarray:
    """Evaluate complex frequency response H(i*omega) for angular frequencies omega (rad/s)."""
    omega_arr = np.asarray(omega, dtype=np.float64)
    if stage.store_id == 1:
        w_1d = np.atleast_1d(omega_arr).ravel()
        with np.errstate(divide="ignore", invalid="ignore"):
            _, h = signal.freqs_zpk(stage.zeros, stage.poles, stage.norm, worN=w_1d)
        h = np.where(np.isfinite(h), h, 0.0 + 0.0j).astype(np.complex128)
        return h.reshape(omega_arr.shape)

    elif stage.store_id == 2:
        freqs = omega_arr / (2.0 * math.pi)
        tab_f = np.asarray(stage.freqs_hz, dtype=np.float64)
        if tab_f.size == 0:
            return np.zeros(omega_arr.shape, dtype=np.complex128)
        tab_a = np.asarray(stage.amplitudes, dtype=np.float64)
        tab_p_raw = np.asarray(stage.phases_deg, dtype=np.float64)
        order = np.argsort(tab_f)
        tab_f = tab_f[order]
        tab_a = tab_a[order]
        tab_p = np.unwrap(np.radians(tab_p_raw[order]))
        amp_interp = np.interp(freqs, tab_f, tab_a, left=0.0, right=0.0)
        ph_interp = np.interp(freqs, tab_f, tab_p, left=0.0, right=0.0)
        return amp_interp * np.exp(1j * ph_interp)

    elif stage.store_id == 3:
        wor_n = np.atleast_1d(omega_arr * stage.dt).ravel()
        with np.errstate(divide="ignore", invalid="ignore"):
            if stage.sos:
                _, h = signal.sosfreqz(np.asarray(stage.sos, dtype=np.float64), worN=wor_n)
            else:
                _, h = signal.freqz(stage.num_a, stage.den_b, worN=wor_n)
        h = np.where(np.isfinite(h), stage.norm * h, 0.0 + 0.0j).astype(np.complex128)
        return h.reshape(omega_arr.shape)

    return np.ones(omega_arr.shape, dtype=np.complex128)


def apply_fft_filter(
    data: np.ndarray,
    dt: float,
    stages: List[FilterStage],
    taper_frac: float = 0.05,
    demean_first: bool = True,
    zero_phase: bool = False,
) -> np.ndarray:
    """Apply one or more FilterStages in the frequency domain matching fftfiltr.c."""
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"dt must be positive and finite, got {dt}")
    x = np.asarray(data, dtype=np.float64).copy()
    n = x.size
    if n == 0 or not stages:
        return x

    if demean_first:
        x = x - np.mean(x)

    # Cosine edge taper on input trace to suppress wrap-around ringing
    if taper_frac > 0.0 and n > 10:
        m = max(1, int(round(n * taper_frac)))
        win = 0.5 * (1.0 - np.cos(math.pi * np.arange(m) / m))
        x[:m] *= win
        x[-m:] *= win[::-1]

    # Next power of 2 >= 2 * n
    nfft = 1
    while nfft < 2 * n:
        nfft <<= 1

    spec = np.fft.rfft(x, n=nfft)
    freqs_hz = np.fft.rfftfreq(nfft, d=dt)
    omega = 2.0 * math.pi * freqs_hz

    total_resp = np.ones_like(spec, dtype=np.complex128)
    for stg in stages:
        total_resp *= evaluate_stage_freq(stg, omega)

    # Zero DC component only if a filter stage has a zero or pole at s=0 (or zero DC gain)
    has_dc_zero_or_pole = any(
        stg.store_id == 1
        and (
            any(abs(z) <= 1e-12 for z in stg.zeros)
            or any(abs(p) <= 1e-12 for p in stg.poles)
        )
        for stg in stages
    )
    if has_dc_zero_or_pole or abs(total_resp[0]) < 1e-12:
        total_resp[0] = 0.0

    if zero_phase:
        total_resp = np.abs(total_resp).astype(np.complex128)

    filtered_spec = spec * total_resp
    out = np.fft.irfft(filtered_spec, n=nfft)[:n]
    return out


def _burg_ar_predict_backward(x: np.ndarray, order: int = 20, n_back: int = 100) -> np.ndarray:
    """Predict n_back samples prior to x[0] using an AR model (matching use_lpc in recfiltr.c)."""
    if x.size <= order * 2:
        return np.zeros(n_back, dtype=np.float64)
    seg = x[: min(x.size, 500)]
    # Fit AR coefficients via Burg's method
    coeffs = burg_ar_coeffs(seg, order)
    # Reverse segment to predict backward from x[0]
    hist = list(seg[:order][::-1])
    pred: List[float] = []
    for _ in range(n_back):
        val = 0.0
        for k in range(order):
            val += coeffs[k] * hist[k]
        pred.append(val)
        hist = [val] + hist[:-1]
    return np.array(pred[::-1], dtype=np.float64)


def burg_ar_coeffs(x: np.ndarray, order: int) -> np.ndarray:
    """Compute autoregressive coefficients a[1..order] using Burg's maximum entropy recursion."""
    n = x.size
    order = max(1, min(order, n // 2 - 1))
    ef = x.astype(np.float64).copy()
    eb = x.astype(np.float64).copy()
    a = np.zeros(order + 1, dtype=np.float64)
    a[0] = 1.0

    for m in range(1, order + 1):
        efp = ef[m:].copy()
        ebp = eb[m - 1 : -1].copy()
        num = -2.0 * np.dot(ebp, efp)
        den = np.dot(efp, efp) + np.dot(ebp, ebp)
        k = num / den if den > 1e-30 else 0.0
        # Update AR polynomial
        a_new = a.copy()
        for i in range(1, m):
            a_new[i] = a[i] + k * a[m - i]
        a_new[m] = k
        a = a_new
        # Update forward/backward errors
        ef[m:] = efp + k * ebp
        eb[m:] = ebp + k * efp

    return -a[1:]


def _normalize_sos(sos: Union[Sequence[Sequence[float]], np.ndarray]) -> np.ndarray:
    """Validate and normalize SOS array of shape (n_sections, 6) so a0 == 1.0."""
    arr = np.asarray(sos, dtype=np.float64)
    if arr.size == 0:
        return np.empty((0, 6), dtype=np.float64)
    if arr.ndim == 1:
        if arr.size != 6:
            raise ValueError(f"1D SOS must have 6 coefficients, got {arr.size}")
        arr = arr.reshape(1, 6)
    elif arr.ndim != 2 or arr.shape[1] != 6:
        raise ValueError(f"SOS array must have shape (n_sections, 6), got {arr.shape}")
    out = arr.copy()
    a0 = out[:, 3]
    if np.any(a0 == 0.0):
        raise ValueError("SOS section has zero a0 denominator coefficient")
    mask = a0 != 1.0
    if np.any(mask):
        out[mask] /= a0[mask, None]
    return out


def sosfilt(
    sos: Union[Sequence[Sequence[float]], np.ndarray],
    x: Union[Sequence[float], np.ndarray],
) -> np.ndarray:
    """Filter 1D signal x using cascaded Second-Order Sections via ``scipy.signal.sosfilt``."""
    x_arr = np.asarray(x, dtype=np.float64)
    if x_arr.ndim != 1:
        raise ValueError(f"sosfilt expects a 1D input array, got shape {x_arr.shape}")
    sos_norm = _normalize_sos(sos)
    if x_arr.size == 0 or sos_norm.shape[0] == 0:
        return x_arr.copy()
    return np.asarray(signal.sosfilt(sos_norm, x_arr), dtype=np.float64)


def sosfiltfilt(
    sos: Union[Sequence[Sequence[float]], np.ndarray],
    x: Union[Sequence[float], np.ndarray],
    padlen: Optional[int] = None,
) -> np.ndarray:
    """Zero-phase forward-backward filtering using ``scipy.signal.sosfiltfilt``."""
    x_arr = np.asarray(x, dtype=np.float64)
    if x_arr.ndim != 1:
        raise ValueError(f"sosfiltfilt expects a 1D input array, got shape {x_arr.shape}")
    sos_norm = _normalize_sos(sos)
    n = x_arr.size
    if n <= 1 or sos_norm.shape[0] == 0:
        return x_arr.copy()

    if padlen is None:
        pad = 3 * (2 * sos_norm.shape[0] + 1)
    else:
        pad = max(0, int(padlen))
    pad = min(pad, n - 1)
    return np.asarray(
        signal.sosfiltfilt(sos_norm, x_arr, padtype="odd", padlen=pad),
        dtype=np.float64,
    )


def _apply_direct_iir_array(a: np.ndarray, b: np.ndarray, work: np.ndarray) -> np.ndarray:
    """Apply direct-form difference equation to 1D array work via ``scipy.signal.lfilter``."""
    return np.asarray(signal.lfilter(a, b, work), dtype=np.float64)


def apply_recursive_filter(
    data: np.ndarray,
    dt: float,
    stages: List[FilterStage],
    use_lpc: bool = False,
    demean_first: bool = True,
    zero_phase: bool = False,
) -> np.ndarray:
    """Apply cascade recursive IIR FilterStages in the time domain matching recfiltr.c."""
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"dt must be positive and finite, got {dt}")
    x = np.asarray(data, dtype=np.float64).copy()
    n = x.size
    if n == 0 or not stages:
        return x

    if demean_first:
        x = x - np.mean(x)

    # Check if any stage is s-plane (store_id=1); if so, convert or apply via FFT
    if any(stg.store_id != 3 for stg in stages):
        return apply_fft_filter(x, dt, stages, demean_first=False, zero_phase=zero_phase)

    if use_lpc and n > 40:
        pre = _burg_ar_predict_backward(x, order=min(20, n // 4), n_back=min(200, n))
        work = np.concatenate([pre, x])
        n_pre = pre.size
    else:
        work = x
        n_pre = 0

    for stg in stages:
        if stg.sos:
            if zero_phase:
                work = sosfiltfilt(stg.sos, work)
                if stg.norm != 1.0:
                    work = work * (stg.norm * stg.norm)
            else:
                work = sosfilt(stg.sos, work)
                if stg.norm != 1.0:
                    work = work * stg.norm
            continue

        a = np.asarray(stg.num_a, dtype=np.float64) * stg.norm
        b = np.asarray(stg.den_b, dtype=np.float64)
        if b.size > 0 and b[0] != 0.0 and b[0] != 1.0:
            a = a / b[0]
            b = b / b[0]

        if zero_phase and work.size > 1:
            pad = min(3 * max(a.size, b.size), work.size - 1)
            if pad > 0:
                left = 2.0 * work[0] - work[1 : pad + 1][::-1]
                right = 2.0 * work[-1] - work[:-1][::-1][:pad]
                ext = np.concatenate([left, work, right])
            else:
                ext = work
            y_fwd = _apply_direct_iir_array(a, b, ext)
            y_bwd = _apply_direct_iir_array(a, b, y_fwd[::-1])
            work = y_bwd[::-1][pad : pad + work.size].copy()
        else:
            work = _apply_direct_iir_array(a, b, work)

    return work[n_pre:]


def _butterworth_splane(
    ftype: str,
    order: int,
    w1: float,
    w2: float,
) -> Tuple[List[complex], List[complex], float]:
    """Construct continuous s-plane (zeros, poles, norm) for Butterworth LP/HP/BP/BS via SciPy."""
    ft = ftype.strip().upper()
    if ft in ("LP", "LOWPASS"):
        z, p, k = signal.butter(order, w1, btype="lowpass", analog=True, output="zpk")
    elif ft in ("HP", "HIGHPASS"):
        z, p, k = signal.butter(order, w1, btype="highpass", analog=True, output="zpk")
    elif ft in ("BP", "BANDPASS"):
        z, p, k = signal.butter(order, [w1, w2], btype="bandpass", analog=True, output="zpk")
    elif ft in ("BS", "BANDSTOP", "BR"):
        z, p, k = signal.butter(order, [w1, w2], btype="bandstop", analog=True, output="zpk")
    else:
        raise ValueError(f"Unknown Butterworth filter type: {ftype}")
    return [complex(v) for v in z], [complex(v) for v in p], float(k)


def butterworth_sos(
    filter_type: str,
    order: int = 3,
    freq_lo: float = 0.5,
    freq_hi: float = 5.0,
    dt: float = 0.05,
) -> np.ndarray:
    """Design a digital Butterworth filter as Second-Order Sections (SOS) via ``scipy.signal.butter``."""
    ftype = filter_type.strip().upper()
    if ftype not in ("LP", "LOWPASS", "HP", "HIGHPASS", "BP", "BANDPASS", "BS", "BANDSTOP", "BR"):
        raise ValueError(f"Unknown Butterworth filter type: {filter_type}")
    if dt <= 0:
        raise ValueError(f"dt must be positive, got {dt}")
    order = max(1, min(16, int(order)))

    nyq = 0.5 / dt
    fs = 1.0 / dt

    if ftype in ("LP", "LOWPASS"):
        f_req = float(freq_lo)
        if f_req > 0.99 * nyq:
            warnings.warn(
                f"Butterworth {ftype} corner frequency {f_req:.4g} Hz clamped below Nyquist ({nyq:.4g} Hz)",
                UserWarning,
                stacklevel=2,
            )
        f1 = max(1e-4, min(f_req, 0.99 * nyq))
        return np.asarray(signal.butter(order, f1, btype="lowpass", output="sos", fs=fs), dtype=np.float64)

    if ftype in ("HP", "HIGHPASS"):
        f_req = float(freq_lo)
        if f_req > 0.99 * nyq:
            warnings.warn(
                f"Butterworth {ftype} corner frequency {f_req:.4g} Hz clamped below Nyquist ({nyq:.4g} Hz)",
                UserWarning,
                stacklevel=2,
            )
        f1 = max(1e-4, min(f_req, 0.99 * nyq))
        return np.asarray(signal.butter(order, f1, btype="highpass", output="sos", fs=fs), dtype=np.float64)

    f_lo_in = min(float(freq_lo), float(freq_hi))
    f_hi_in = max(float(freq_lo), float(freq_hi))
    if f_lo_in > 0.985 * nyq or f_hi_in > 0.99 * nyq:
        warnings.warn(
            f"Butterworth {ftype} corner frequencies ({f_lo_in:.4g}, {f_hi_in:.4g}) Hz clamped below Nyquist ({nyq:.4g} Hz)",
            UserWarning,
            stacklevel=2,
        )
    f1 = max(1e-4, min(f_lo_in, 0.985 * nyq))
    f2 = max(f1 + 1e-4, min(f_hi_in, 0.99 * nyq))
    btype = "bandpass" if ftype in ("BP", "BANDPASS") else "bandstop"
    return np.asarray(signal.butter(order, [f1, f2], btype=btype, output="sos", fs=fs), dtype=np.float64)


def design_butterworth_stages(
    filter_type: str,
    order: int = 3,
    freq_lo: float = 0.5,
    freq_hi: float = 5.0,
    dt: Optional[float] = None,
    recursive: bool = True,
) -> List[FilterStage]:
    """Design Butterworth LP, HP, BP, or BS filter matching butfreq.c and butrec.c.

    Parameters
    ----------
    filter_type : 'LP', 'HP', 'BP', or 'BS'
    order : int (number of poles, clamped to 1..16)
    freq_lo : low corner frequency in Hz (or single corner for LP/HP)
    freq_hi : high corner frequency in Hz (for BP/BS)
    dt : sample interval in seconds (required if recursive=True)
    recursive : if True and dt is given, return bilinear-transformed recursive SOS stage (store_id=3);
                otherwise return continuous s-plane pole-zero stage (store_id=1).
    """
    ftype = filter_type.strip().upper()
    if ftype not in ("LP", "LOWPASS", "HP", "HIGHPASS", "BP", "BANDPASS", "BS", "BANDSTOP", "BR"):
        raise ValueError(f"Unknown Butterworth filter type: {filter_type}")
    order = max(1, min(16, int(order)))

    if not recursive or dt is None or dt <= 0:
        if ftype in ("LP", "LOWPASS", "HP", "HIGHPASS"):
            f1 = max(1e-5, freq_lo)
            f2 = f1
        else:
            f1 = max(1e-5, min(freq_lo, freq_hi))
            f2 = max(f1 + 1e-4, max(freq_lo, freq_hi))
        w1 = 2.0 * math.pi * f1
        w2 = 2.0 * math.pi * f2
        s_zeros, s_poles, norm = _butterworth_splane(ftype, order, w1, w2)
        return [
            FilterStage(
                store_id=1,
                norm=norm,
                zeros=s_zeros,
                poles=s_poles,
                comment=f"BUTTER_{ftype}_{order}_{freq_lo}_{freq_hi}",
            )
        ]

    # Bilinear transform s -> (2/dt) * (1 - z^{-1}) / (1 + z^{-1}) via numerically stable SOS
    return [_bilinear_stage_from_butter(ftype, order, freq_lo, freq_hi, dt)]


def _sos_to_direct_poly(sos: np.ndarray) -> Tuple[List[float], List[float]]:
    """Convolve low-order SOS biquads into direct-form polynomials via ``scipy.signal.sos2tf``."""
    b, a = signal.sos2tf(sos)
    return [float(v) for v in b], [float(v) for v in a]


def _bilinear_stage_from_butter(
    ftype: str,
    order: int,
    freq_lo: float,
    freq_hi: float,
    dt: float,
) -> FilterStage:
    """Bilinear transform Butterworth design into a numerically stable SOS FilterStage."""
    sos_arr = butterworth_sos(ftype, order, freq_lo, freq_hi, dt)
    if order <= 4:
        poly_num, poly_den = _sos_to_direct_poly(sos_arr)
    else:
        poly_num, poly_den = [], []

    return FilterStage(
        store_id=3,
        norm=1.0,
        dt=dt,
        num_a=poly_num,
        den_b=poly_den,
        sos=sos_arr.tolist(),
        comment=f"BUTTER_REC_{ftype}_{order}_{freq_lo}_{freq_hi}",
    )


def load_named_filter(
    filter_expr: str,
    stream: str = "grfo-bh-z",
    epoch: Optional[float] = None,
    dt: float = 0.05,
    config: Optional[SHMConfig] = None,
) -> List[FilterStage]:
    """Resolve an SHM filter expression (e.g. 'WWSSN_SP', '-GRSN+WWSSN_SP', 'STS2_M_WWSSN_SP',
    'BP 0.7 2.0 3', or a .FLF/.FLR filename) into a list of FilterStages.
    """
    cfg = config or get_config()
    expr = filter_expr.strip()
    if not expr or expr.upper() == "NONE":
        return []

    # Check if expr is a Butterworth shorthand like "BP 0.8 3.0 3" or "BUTTER BP 0.8 3.0 3"
    parts = expr.split()
    if parts[0].upper() in ("LP", "HP", "BP", "BS", "BUTTER"):
        idx = 1 if parts[0].upper() == "BUTTER" else 0
        ft = parts[idx].upper()
        f_lo = float(parts[idx + 1]) if len(parts) > idx + 1 else 1.0
        if ft in ("LP", "HP"):
            order = int(parts[idx + 2]) if len(parts) > idx + 2 else 3
            return design_butterworth_stages(ft, order=order, freq_lo=f_lo, dt=dt, recursive=True)
        f_hi = float(parts[idx + 2]) if len(parts) > idx + 2 else 5.0
        order = int(parts[idx + 3]) if len(parts) > idx + 3 else 3
        return design_butterworth_stages(ft, order=order, freq_lo=f_lo, freq_hi=f_hi, dt=dt, recursive=True)

    # Resolve exact file path / exact catalog filename before interpreting +/- chains
    exact_path = _find_exact_filter_file(expr, cfg)
    if exact_path is not None:
        return parse_filter_file(exact_path)

    # Check if expr is a chain of '+' or '-' filter tokens (e.g. "-STS2+WWSSN_SP" or "A-B")
    if "+" in expr or "-" in expr:
        stages: List[FilterStage] = []
        for tok in re.findall(r"[+-]?[^+-]+", expr):
            tok_s = tok.strip()
            inv = tok_s.startswith("-")
            name = tok_s.lstrip("+-").strip()
            if not name:
                continue
            sub_stages = _resolve_single_filter_file(name, stream, epoch, dt, cfg)
            for stg in sub_stages:
                stages.append(stg.inverted() if inv else stg)
        return stages

    return _resolve_single_filter_file(expr, stream, epoch, dt, cfg)


def _filter_search_dirs(cfg: SHMConfig) -> List[str]:
    return [
        cfg.filter_dir,
        os.path.join(cfg.filter_dir, "iaspei"),
        os.path.join(cfg.filter_dir, "classic"),
    ]


def _find_exact_filter_file(name: str, cfg: SHMConfig) -> Optional[str]:
    stripped = name.strip()
    if not stripped:
        return None
    if os.path.isfile(stripped):
        return stripped

    uname = stripped.upper()
    candidates: List[str] = []
    for ext in ("", ".FLF", ".FLR", ".FLT", ".flf", ".flr", ".flt"):
        candidates.append(stripped + ext)
        candidates.append(uname + ext)

    for sdir in _filter_search_dirs(cfg):
        if not os.path.isdir(sdir):
            continue
        dir_map = {fn.upper(): os.path.join(sdir, fn) for fn in os.listdir(sdir)}
        for cand in candidates:
            cu = cand.upper()
            if cu in dir_map and os.path.isfile(dir_map[cu]):
                return dir_map[cu]
    return None


def _resolve_single_filter_file(
    name: str,
    stream: str,
    epoch: Optional[float],
    dt: float,
    cfg: SHMConfig,
) -> List[FilterStage]:
    """Find and load a single filter name from SHM's filter directory or synthesize it."""
    exact_path = _find_exact_filter_file(name, cfg)
    if exact_path is not None:
        return parse_filter_file(exact_path)

    uname = name.strip().upper()
    srate_int = int(round(1.0 / dt)) if dt > 0 else 20
    tf_prefix = cfg.get_transfer_prefix(stream, epoch)

    # Rate-specific / instrument-specific simulation filter patterns in filter/
    candidates: List[str] = [
        f"G_{uname}.FLF",
        f"{srate_int}HZ_{uname}.FLR",
        f"{srate_int}HZ_{tf_prefix}_S+G_{uname}.FLR",
        f"{srate_int}HZ_{tf_prefix}_S+{uname}.FLR",
        f"{tf_prefix}_S+G_{uname}.FLF",
        f"{tf_prefix}_S+{uname}.FLF",
        f"{srate_int}HZ_{tf_prefix}_{uname}.FLR",
        f"{tf_prefix}_M_{uname}.FLF",
        f"{tf_prefix}_{uname}.FLF",
        f"STS2_M_{uname}.FLF",
        f"{srate_int}HZ_STS2_{uname}.FLR",
        f"GRSN_M_{uname}.FLF",
        f"{srate_int}HZ_GRSN_{uname}.FLR",
        f"{srate_int}HZ_GRSN_S+G_{uname}.FLR",
        f"GRF_M_{uname}.FLF",
        f"{srate_int}HZ_GRF_{uname}.FLR",
        f"{srate_int}HZ_GRF_S+G_{uname}.FLR",
    ]

    for sdir in _filter_search_dirs(cfg):
        if not os.path.isdir(sdir):
            continue
        dir_map = {fn.upper(): os.path.join(sdir, fn) for fn in os.listdir(sdir)}
        for cand in candidates:
            cu = cand.upper()
            if cu in dir_map and os.path.isfile(dir_map[cu]):
                return parse_filter_file(dir_map[cu])

    # Fallback synthetic pole-zero definitions for standard seismometers
    return [_synthetic_simulation_stage(uname)]


def _synthetic_simulation_stage(uname: str) -> FilterStage:
    """Synthetic s-plane pole-zero simulation response when no external file matches."""
    if "WWSSN_SP" in uname:
        # Short-period WWSSN (~1 Hz peak) with velocity-to-displacement integration zero/pole
        w0 = 2.0 * math.pi * 1.0
        return FilterStage(
            store_id=1,
            norm=w0 * w0,
            zeros=[0j, 0j],
            poles=[
                complex(-0.7 * w0, 0.714 * w0),
                complex(-0.7 * w0, -0.714 * w0),
                complex(-w0, 0.0),
            ],
            comment="SYNTH_WWSSN_SP",
        )
    if "WWSSN_LP" in uname or "SRO_LP" in uname:
        w0 = 2.0 * math.pi / 15.0
        return FilterStage(
            store_id=1,
            norm=w0 * w0,
            zeros=[0j, 0j],
            poles=[
                complex(-0.7 * w0, 0.714 * w0),
                complex(-0.7 * w0, -0.714 * w0),
                complex(-w0, 0.0),
            ],
            comment=f"SYNTH_{uname}",
        )
    if "WOODAND" in uname:
        # Wood-Anderson torsion seismometer: T0=0.8s, h=0.8 (IASPEI standard gain=1 or 2080)
        w0 = 2.0 * math.pi / 0.8
        h = 0.8
        wd = w0 * math.sqrt(1.0 - h * h)
        return FilterStage(
            store_id=1,
            norm=1.0,
            zeros=[0j],
            poles=[complex(-h * w0, wd), complex(-h * w0, -wd)],
            comment="SYNTH_WOODAND",
        )
    if "KIRNOS" in uname or "DISPLACE" in uname:
        # Broadband displacement restitution (high-passed integration at 0.02 Hz)
        w0 = 2.0 * math.pi * 0.02
        return FilterStage(
            store_id=1,
            norm=1.0,
            zeros=[0j],
            poles=[complex(-0.707 * w0, 0.707 * w0), complex(-0.707 * w0, -0.707 * w0)],
            comment=f"SYNTH_{uname}",
        )
    # Default bandpass 0.7 - 3.0 Hz
    return design_butterworth_stages("BP", order=3, freq_lo=0.7, freq_hi=3.0, recursive=False)[0]


def compute_filter_settle_sec(
    stages_or_expr: Union[None, str, Sequence[FilterStage]] = None,
    dt: float = 0.05,
    order: Optional[int] = None,
    freq_lo: Optional[float] = None,
) -> float:
    """Estimate filter transient settling time in seconds (M-17).

    Uses ``tau_settle ~= N / (2 * pi * f_c)`` for Butterworth designs (or when explicit
    ``order`` and ``freq_lo`` are provided), and falls back to the 99%-energy / 1%-envelope
    impulse-response decay time for arbitrary ``.FLF`` / ``.FLR`` / ``.FLT`` stages.
    """
    if order is not None and freq_lo is not None and float(freq_lo) > 0.0:
        return max(0.0, float(order) / (2.0 * math.pi * float(freq_lo)))

    if stages_or_expr is None:
        return 0.0

    stages: List[FilterStage] = []
    if isinstance(stages_or_expr, str):
        expr = stages_or_expr.strip()
        if not expr or expr.upper() == "NONE":
            return 0.0
        parts = expr.split()
        if parts[0].upper() in ("LP", "HP", "BP", "BS", "BUTTER"):
            idx = 1 if parts[0].upper() == "BUTTER" else 0
            ft = parts[idx].upper()
            f_lo = float(parts[idx + 1]) if len(parts) > idx + 1 else 1.0
            if ft in ("LP", "HP"):
                parsed_order = int(parts[idx + 2]) if len(parts) > idx + 2 else 3
            else:
                parsed_order = int(parts[idx + 3]) if len(parts) > idx + 3 else 3
            n_ord = int(order) if order is not None else parsed_order
            fc = float(freq_lo) if freq_lo is not None else f_lo
            if fc > 0.0:
                return max(0.0, float(n_ord) / (2.0 * math.pi * fc))
        stages = load_named_filter(expr, dt=dt)
    else:
        stages = list(stages_or_expr)

    if not stages:
        return 0.0

    # Check if single Butterworth stage with encoded metadata in comment
    if len(stages) == 1:
        m = re.match(
            r"^BUTTER_(?:REC_)?(?:LP|LOWPASS|HP|HIGHPASS|BP|BANDPASS|BS|BANDSTOP|BR)_(\d+)_([0-9eE.+_-]+)_([0-9eE.+_-]+)$",
            stages[0].comment.strip(),
        )
        if m:
            n_ord = int(order) if order is not None else int(m.group(1))
            fc = float(freq_lo) if freq_lo is not None else float(m.group(2))
            if fc > 0.0:
                return max(0.0, float(n_ord) / (2.0 * math.pi * fc))

    dt_eff = dt if dt > 0.0 else (stages[0].dt if stages[0].dt > 0.0 else 0.05)
    n_imp = min(max(2048, int(round(60.0 / max(dt_eff, 1e-4)))), 16384)
    imp = np.zeros(n_imp, dtype=np.float64)
    imp[0] = 1.0

    if all(s.store_id == 3 for s in stages):
        h = apply_recursive_filter(imp, dt_eff, stages, use_lpc=False, demean_first=False)
    else:
        h = apply_fft_filter(imp, dt_eff, stages, taper_frac=0.0, demean_first=False)

    energy = h * h
    total_e = float(np.sum(energy))
    if not math.isfinite(total_e) or total_e <= 1e-30:
        return 0.0
    cum_e = np.cumsum(energy)
    idx_99 = int(np.searchsorted(cum_e, 0.99 * total_e))
    peak = float(np.max(np.abs(h)))
    above = np.where(np.abs(h) > 0.01 * peak)[0]
    idx_env = int(above[-1]) if above.size > 0 else idx_99
    idx_settle = max(1, idx_99 if idx_99 > 0 else idx_env)
    return float(idx_settle) * dt_eff


def _compute_autocut_slice(
    n: int,
    dt: float,
    settle_sec: float,
    zero_phase: bool = False,
    min_samples: int = 8,
) -> Tuple[int, int]:
    """Compute safe [start_idx, end_idx) slice bounds without ever producing an empty array."""
    if n <= 0:
        return 0, 0
    if dt <= 0.0 or settle_sec <= 0.0 or n <= 1:
        return 0, n

    n_cut = max(0, int(round(settle_sec / dt)))
    if n_cut == 0:
        return 0, n

    keep_min = min(n, max(1, int(min_samples)))
    max_total_cut = max(0, n - keep_min)
    if zero_phase:
        n_start = min(n_cut, max_total_cut // 2)
        n_end = min(n_cut, max_total_cut - n_start)
    else:
        n_start = min(n_cut, max_total_cut)
        n_end = 0
    return n_start, n - n_end


def autocut_array(
    data: Union[Sequence[float], np.ndarray],
    dt: float = 0.05,
    settle_sec: float = 0.0,
    zero_phase: bool = False,
    min_samples: int = 8,
) -> np.ndarray:
    """Trim startup (and tail if zero_phase=True) ringing transient from a 1D signal array."""
    arr = np.asarray(data, dtype=np.float64)
    start_idx, end_idx = _compute_autocut_slice(
        arr.size, dt, settle_sec, zero_phase=zero_phase, min_samples=min_samples
    )
    return arr[start_idx:end_idx].copy()


def autocut_trace(
    tr: Trace,
    settle_sec: Optional[float] = None,
    stages: Optional[List[FilterStage]] = None,
    zero_phase: bool = False,
    in_place: bool = False,
    min_samples: int = 8,
) -> Trace:
    """Trim filter startup ringing transient (and tail if zero_phase=True) from a Trace,
    advancing ``start_epoch`` consistently while never returning an empty trace.
    """
    if settle_sec is None:
        if stages is not None:
            eff_settle = compute_filter_settle_sec(stages, dt=tr.delta)
        elif tr.filter_name and tr.filter_name.upper() != "NONE":
            eff_settle = compute_filter_settle_sec(tr.filter_name, dt=tr.delta)
        else:
            eff_settle = 0.0
    else:
        eff_settle = max(0.0, float(settle_sec))

    out_tr = tr if in_place else tr.copy()
    start_idx, end_idx = _compute_autocut_slice(
        out_tr.length,
        out_tr.delta,
        eff_settle,
        zero_phase=zero_phase,
        min_samples=min_samples,
    )
    if start_idx > 0 or end_idx < out_tr.length:
        out_tr.data = out_tr.data[start_idx:end_idx].copy()
        out_tr.start_epoch = out_tr.start_epoch + start_idx * out_tr.delta
    return out_tr


def restitute_trace_obspy(
    tr: Trace,
    output: str = "VEL",
    pre_filt: Optional[Tuple[float, float, float, float]] = None,
    water_level: float = 60.0,
    simulate_wood_anderson: bool = False,
    inventory: Optional[Any] = None,
) -> Trace:
    """Restitute a Trace using ObsPy's full StationXML ``remove_response()`` (and optional Wood-Anderson simulation).

    SHM stores trace data in nm/s (or nm). This converts back to raw counts using ``tr.calib``,
    runs ObsPy ``remove_response`` (output in SI m/s or m), and converts back to SHM nm/s or nm.
    When ``simulate_wood_anderson=True``, output is converted to Wood-Anderson mm (``WA_MM``).
    """
    from shm_app.io.obspy_bridge import shm_trace_to_obspy

    obs_tr = shm_trace_to_obspy(tr, raw_counts=True)
    resp = getattr(tr, "obspy_response", None)
    if resp is not None:
        obs_tr.stats.response = resp

    if pre_filt is None and obs_tr.stats.npts > 8:
        nyq = 0.5 / max(1e-6, float(tr.delta))
        f1 = max(0.005, min(0.02, 0.05 * nyq))
        f2 = max(f1 * 1.5, min(0.05, 0.1 * nyq))
        f3 = max(f2 * 1.5, 0.85 * nyq)
        f4 = max(f3 * 1.05, 0.98 * nyq)
        pre_filt = (f1, f2, f3, f4)

    obs_tr.detrend("demean")
    obs_tr.taper(max_percentage=0.05, type="cosine")

    if simulate_wood_anderson:
        obs_tr.remove_response(
            inventory=inventory,
            output="VEL",
            pre_filt=pre_filt,
            water_level=water_level,
        )
        paz_wa = {
            "poles": [-6.2831853 + 4.71238898j, -6.2831853 - 4.71238898j],
            "zeros": [0j, 0j],
            "gain": 1.0,
            "sensitivity": 2080.0,
        }
        obs_tr.simulate(paz_remove=None, paz_simulate=paz_wa, water_level=water_level)
        out_tr = tr.copy()
        # ObsPy velocity (m/s) * 2080 -> WA displacement (m) * 1e3 -> WA_MM (mm)
        out_tr.data = np.asarray(obs_tr.data, dtype=np.float64) * 1e3
        out_tr.filter_name = "WOODAND"
        out_tr.extra_headers["ampl_unit"] = "WA_MM"
        out_tr.extra_headers["wa_static_gain"] = 2080.0
        return out_tr

    obs_tr.remove_response(
        inventory=inventory,
        output=output.upper(),
        pre_filt=pre_filt,
        water_level=water_level,
    )
    out_tr = tr.copy()
    out_tr.extra_headers.pop("ampl_unit", None)
    out_tr.extra_headers.pop("wa_static_gain", None)
    out_tr.data = np.asarray(obs_tr.data, dtype=np.float64) * 1e9  # SI m -> nm
    out_tr.filter_name = "DISPLACE" if output.upper() == "DISP" else "RESTITUTE"
    return out_tr


def filter_trace(
    tr: Trace,
    filter_expr: str,
    mode: str = "AUTO",
    use_lpc: bool = False,
    taper_frac: float = 0.05,
    config: Optional[SHMConfig] = None,
    autocut: bool = False,
    zero_phase: bool = False,
) -> Trace:
    """Return a filtered copy of tr using filter_expr ('WWSSN_SP', 'BP 0.7 2.0 3', etc.)."""
    expr_up = filter_expr.strip().upper()
    if expr_up in ("RESTITUTE", "DISPLACE", "WOODAND"):
        resp = getattr(tr, "obspy_response", None)
        if resp is None and config is not None and hasattr(config, "get_obspy_response"):
            resp = config.get_obspy_response(tr.network, tr.station, tr.locid, tr.channel3, tr.start_epoch)
        if resp is not None:
            tr_with_resp = tr.copy()
            tr_with_resp.obspy_response = resp
            if expr_up == "WOODAND":
                return restitute_trace_obspy(tr_with_resp, simulate_wood_anderson=True)
            if expr_up == "DISPLACE":
                return restitute_trace_obspy(tr_with_resp, output="DISP")
            return restitute_trace_obspy(tr_with_resp, output="VEL")

    stages = load_named_filter(
        filter_expr,
        stream=tr.stream_name,
        epoch=tr.start_epoch,
        dt=tr.delta,
        config=config,
    )
    out_tr = tr.copy()
    out_tr.extra_headers.pop("ampl_unit", None)
    out_tr.extra_headers.pop("wa_static_gain", None)
    if not stages:
        out_tr.filter_name = "NONE"
        return out_tr

    use_rec = mode.upper().startswith("R") or (
        mode.upper() == "AUTO" and all(s.store_id == 3 for s in stages)
    )
    if use_rec:
        out_tr.data = apply_recursive_filter(
            tr.data, tr.delta, stages, use_lpc=use_lpc, zero_phase=zero_phase
        )
    else:
        out_tr.data = apply_fft_filter(
            tr.data, tr.delta, stages, taper_frac=taper_frac, zero_phase=zero_phase
        )
    out_tr.filter_name = filter_expr.strip()
    if "WOODAND" in filter_expr.upper():
        dt_eff = max(1e-6, float(tr.delta))
        f_ref = min(3.0, 0.2 / dt_eff)
        w_ref = np.array([2.0 * math.pi * f_ref], dtype=np.float64)
        h_ref = np.ones(1, dtype=np.complex128)
        for stg in stages:
            h_ref = h_ref * evaluate_stage_freq(stg, w_ref)
        g_hf = float(np.abs(h_ref[0]) * w_ref[0])
        if 0.0005 < g_hf < 0.01:
            if any(stg.store_id == 3 and abs(stg.norm - 0.0028) < 1e-4 for stg in stages):
                wa_gain = 2800.0
            elif any(
                abs(stg.norm - 0.00208) < 1e-4 or "IASPEI" in (stg.comment or "").upper()
                for stg in stages
            ) or g_hf < 0.0022:
                wa_gain = 2080.0
            else:
                wa_gain = 2800.0 if g_hf >= 0.00225 else 2080.0
            out_tr.extra_headers["ampl_unit"] = "WA_MM"
            out_tr.extra_headers["wa_static_gain"] = wa_gain
    if autocut:
        autocut_trace(out_tr, stages=stages, zero_phase=zero_phase, in_place=True)
    return out_tr


def restitute_ground_displacement_nm(
    raw_ampl: float,
    period_sec: float,
    filter_name: str = "NONE",
) -> float:
    """Restitute true ground displacement amplitude in nm from measured trace amplitude (in nm/s or nm)
    and dominant period_sec, matching cu_ampl_restitution in cblib.c.
    """
    if period_sec <= 0.0:
        return abs(raw_ampl)

    fn = (filter_name or "NONE").upper()
    # If a displacement simulation filter (WWSSN_SP, WWSSN_LP, WOODAND, KIRNOS, DISPLACE) is already applied,
    # its output on velocity-calibrated traces is already in nm (up to the simulation filter transfer gain at period_sec).
    if any(k in fn for k in ("DISPLACE", "KIRNOS", "WOODAND", "WWSSN", "SRO", "LRSM")):
        return abs(raw_ampl)

    # Otherwise trace is in velocity (nm/s): convert to displacement (nm) via A_disp = A_vel * T / (2*pi)
    return abs(raw_ampl) * period_sec / (2.0 * math.pi)
