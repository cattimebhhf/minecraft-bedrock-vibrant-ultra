"""
noise.py - Blazing-fast, 100% seamless periodic procedural noise & pattern synthesis.

Wraps the OpenMP-accelerated C library (_fastnoise.so) via ctypes with zero-copy
NumPy float32 buffers, plus a clean vectorized NumPy fallback.

All 2D fields are mathematically periodic (toroidal) over [0, 1) x [0, 1), and
3D animated fields are periodic over [0, 1) x [0, 1) x [0, 1) so frames loop
smoothly with zero spatial or temporal seams.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np

SizeLike = Union[int, Tuple[int, int]]
Period2Like = Union[int, Tuple[int, int]]
Period3Like = Union[int, Tuple[int, int, int]]

_MODE_MAP = {
    "fbm": 0,
    "perlin": 0,
    "gradient": 0,
    "ridged": 1,
    "turbulence": 2,
    "billow": 2,
    "value": 3,
}

_METRIC_MAP = {
    "euclidean": 0,
    "manhattan": 1,
    "chebyshev": 2,
    "euclidean_sq": 3,
}

_F32_PTR = ctypes.POINTER(ctypes.c_float)
_U8_PTR = ctypes.POINTER(ctypes.c_uint8)


def _load_fastnoise() -> Optional[ctypes.CDLL]:
    so_path = Path(__file__).resolve().parent / "_fastnoise.so"
    if not so_path.exists():
        return None
    try:
        lib = ctypes.CDLL(str(so_path))
    except OSError:
        return None

    lib.fn_fbm_2d.argtypes = [
        _F32_PTR, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_float, ctypes.c_float,
        ctypes.c_uint32, ctypes.c_int,
        ctypes.c_float, ctypes.c_float,
    ]
    lib.fn_fbm_2d.restype = None

    lib.fn_domain_warp_fbm_2d.argtypes = [
        _F32_PTR, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_float, ctypes.c_float,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ctypes.c_uint32, ctypes.c_int, ctypes.c_int,
    ]
    lib.fn_domain_warp_fbm_2d.restype = None

    lib.fn_worley_2d.argtypes = [
        _F32_PTR, _F32_PTR, _F32_PTR, _F32_PTR,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_uint32, ctypes.c_int,
        _F32_PTR, _F32_PTR, ctypes.c_float,
    ]
    lib.fn_worley_2d.restype = None

    lib.fn_fbm_3d_slice.argtypes = [
        _F32_PTR, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float,
        ctypes.c_int, ctypes.c_float, ctypes.c_float,
        ctypes.c_uint32, ctypes.c_int,
    ]
    lib.fn_fbm_3d_slice.restype = None

    lib.fn_worley_3d_slice.argtypes = [
        _F32_PTR, _F32_PTR, _F32_PTR, _F32_PTR,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_uint32, ctypes.c_int,
    ]
    lib.fn_worley_3d_slice.restype = None

    lib.fn_masonry_grid.argtypes = [
        _F32_PTR, _F32_PTR, _F32_PTR, _F32_PTR, _F32_PTR, _F32_PTR,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_uint32,
        _F32_PTR, _F32_PTR, ctypes.c_float,
    ]
    lib.fn_masonry_grid.restype = None

    lib.fn_height_to_normal.argtypes = [
        _F32_PTR, _U8_PTR,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_int, ctypes.c_int,
    ]
    lib.fn_height_to_normal.restype = None

    lib.fn_renormalize_normal.argtypes = [
        _U8_PTR, _U8_PTR,
        ctypes.c_int, ctypes.c_int,
    ]
    lib.fn_renormalize_normal.restype = None

    lib.fn_color_ramp.argtypes = [
        _F32_PTR, _U8_PTR, ctypes.c_int,
        _F32_PTR, _F32_PTR, ctypes.c_int, ctypes.c_int,
    ]
    lib.fn_color_ramp.restype = None

    lib.fn_box_blur_2d.argtypes = [
        _F32_PTR, _F32_PTR,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.fn_box_blur_2d.restype = None

    lib.fn_apply_cavity_edge.argtypes = [
        _U8_PTR, _U8_PTR,
        _F32_PTR, _F32_PTR, _F32_PTR,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_int,
    ]
    lib.fn_apply_cavity_edge.restype = None

    lib.fn_vibrant_harmonize.argtypes = [
        _U8_PTR, _U8_PTR,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
    ]
    lib.fn_vibrant_harmonize.restype = None

    lib.fn_pack_mer.argtypes = [
        _F32_PTR, _F32_PTR, _F32_PTR, _F32_PTR,
        _U8_PTR, ctypes.c_int, ctypes.c_int,
    ]
    lib.fn_pack_mer.restype = None

    lib.fn_apply_micro_detail.argtypes = [
        _U8_PTR, _U8_PTR,
        _F32_PTR, _F32_PTR,
        _F32_PTR, _F32_PTR,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float,
    ]
    lib.fn_apply_micro_detail.restype = None

    return lib


_LIB: Optional[ctypes.CDLL] = _load_fastnoise()
HAS_FASTNOISE: bool = _LIB is not None


def _f32_ptr(arr: Optional[np.ndarray]) -> _F32_PTR:
    if arr is None:
        return ctypes.cast(0, _F32_PTR)
    return arr.ctypes.data_as(_F32_PTR)


def _u8_ptr(arr: np.ndarray) -> _U8_PTR:
    return arr.ctypes.data_as(_U8_PTR)


def parse_size(size: SizeLike) -> Tuple[int, int]:
    """Convert int N or (H, W) tuple into validated (height, width)."""
    if isinstance(size, (int, np.integer)):
        n = int(size)
        if n <= 0:
            raise ValueError(f"size must be positive, got {n}")
        return n, n
    h, w = int(size[0]), int(size[1])
    if h <= 0 or w <= 0:
        raise ValueError(f"size dimensions must be positive, got {(h, w)}")
    return h, w


def _parse_period2(period: Period2Like) -> Tuple[int, int]:
    if isinstance(period, (int, np.integer)):
        p = max(1, int(period))
        return p, p
    return max(1, int(period[0])), max(1, int(period[1]))


def _parse_period3(period: Period3Like) -> Tuple[int, int, int]:
    if isinstance(period, (int, np.integer)):
        p = max(1, int(period))
        return p, p, p
    return max(1, int(period[0])), max(1, int(period[1])), max(1, int(period[2]))


def _mode_code(mode: str) -> int:
    key = mode.lower()
    if key not in _MODE_MAP:
        raise ValueError(f"Unknown noise mode {mode!r}; expected one of {sorted(_MODE_MAP)}")
    return _MODE_MAP[key]


def _metric_code(metric: str) -> int:
    key = metric.lower()
    if key not in _METRIC_MAP:
        raise ValueError(f"Unknown Worley metric {metric!r}; expected one of {sorted(_METRIC_MAP)}")
    return _METRIC_MAP[key]


# ---------- Vectorized NumPy Fallback (used only if _fastnoise.so unavailable) ----------

_NP_GRAD2 = np.array([
    [np.cos(2.0 * np.pi * i / 16.0), np.sin(2.0 * np.pi * i / 16.0)]
    for i in range(16)
], dtype=np.float32)


def _np_hash2(x: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
    seed_term = np.uint32(((int(seed) & 0xFFFFFFFF) * 1442695041) & 0xFFFFFFFF)
    with np.errstate(over="ignore"):
        h = (
            x.astype(np.uint32) * np.uint32(374761393)
            + y.astype(np.uint32) * np.uint32(668265263)
            + seed_term
        )
        h = (h ^ (h >> np.uint32(13))) * np.uint32(1274126177)
    return h ^ (h >> np.uint32(16))


def _np_periodic_grad2(u: np.ndarray, v: np.ndarray, px: int, py: int, seed: int) -> np.ndarray:
    gx = u * px
    gy = v * py
    ix = np.floor(gx).astype(np.int32)
    iy = np.floor(gy).astype(np.int32)
    fx = (gx - ix).astype(np.float32)
    fy = (gy - iy).astype(np.float32)

    x0 = np.mod(ix, px)
    x1 = np.mod(x0 + 1, px)
    y0 = np.mod(iy, py)
    y1 = np.mod(y0 + 1, py)

    fu = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0)
    fv = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0)

    def gdot(cx: np.ndarray, cy: np.ndarray, dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
        idx = _np_hash2(cx, cy, seed) & np.uint32(15)
        g = _NP_GRAD2[idx]
        return g[..., 0] * dx + g[..., 1] * dy

    n00 = gdot(x0, y0, fx, fy)
    n10 = gdot(x1, y0, fx - 1.0, fy)
    n01 = gdot(x0, y1, fx, fy - 1.0)
    n11 = gdot(x1, y1, fx - 1.0, fy - 1.0)

    nx0 = n00 + fu * (n10 - n00)
    nx1 = n01 + fu * (n11 - n01)
    return (nx0 + fv * (nx1 - nx0)) * np.float32(1.41421356)


def _np_fbm_2d(
    h: int, w: int, px: int, py: int,
    octaves: int, persistence: float, lacunarity: float,
    seed: int, mode: int, phase_x: float, phase_y: float,
) -> np.ndarray:
    u = (np.arange(w, dtype=np.float32) / np.float32(w) + np.float32(phase_x))[None, :]
    v = (np.arange(h, dtype=np.float32) / np.float32(h) + np.float32(phase_y))[:, None]
    out = np.zeros((h, w), dtype=np.float32)
    amp = 1.0
    norm = 0.0
    freq = 1.0
    weight = np.ones((h, w), dtype=np.float32)

    for o in range(octaves):
        opx = max(1, int(round(px * freq)))
        opy = max(1, int(round(py * freq)))
        n = _np_periodic_grad2(u, v, opx, opy, seed + o * 1013)
        if mode == 1:
            sig = np.clip(1.0 - np.abs(n), 0.0, 1.0)
            sig = sig * sig * weight
            weight = np.clip(sig * 1.8, 0.0, 1.0)
            out += amp * sig
        elif mode == 2:
            out += amp * np.abs(n)
        else:
            out += amp * n
        norm += amp
        amp *= persistence
        freq *= lacunarity

    out /= max(norm, 1e-8)
    if mode in (0, 3):
        out = 0.5 + 0.5 * out
    return np.clip(out, 0.0, 1.0).astype(np.float32)


# ---------- Public Math Utilities ----------

def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    """Hermite smoothstep interpolation in [0, 1]."""
    denom = max(abs(edge1 - edge0), 1e-8) * (1.0 if edge1 >= edge0 else -1.0)
    t = np.clip((x - edge0) / denom, 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def normalize01(arr: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Linearly rescale array to [0, 1] float32."""
    a = np.asarray(arr, dtype=np.float32)
    lo = float(a.min())
    hi = float(a.max())
    if hi - lo < eps:
        return np.zeros_like(a, dtype=np.float32)
    return ((a - lo) / (hi - lo)).astype(np.float32)


def remap(
    arr: np.ndarray,
    in_min: float,
    in_max: float,
    out_min: float = 0.0,
    out_max: float = 1.0,
    clamp: bool = True,
) -> np.ndarray:
    """Remap values linearly from [in_min, in_max] to [out_min, out_max]."""
    t = (np.asarray(arr, dtype=np.float32) - np.float32(in_min)) / np.float32(max(in_max - in_min, 1e-8))
    if clamp:
        t = np.clip(t, 0.0, 1.0)
    return (np.float32(out_min) + t * np.float32(out_max - out_min)).astype(np.float32)


# ---------- Public 2D Periodic Noise Functions ----------

def fbm(
    size: SizeLike,
    period: Period2Like = 8,
    octaves: int = 5,
    persistence: float = 0.5,
    lacunarity: float = 2.0,
    seed: int = 0,
    phase: Tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """Seamless periodic 2D gradient Perlin fBm noise in [0, 1] float32."""
    return _fbm_dispatch(size, period, octaves, persistence, lacunarity, seed, mode="fbm", phase=phase)


def ridged_fbm(
    size: SizeLike,
    period: Period2Like = 8,
    octaves: int = 5,
    persistence: float = 0.5,
    lacunarity: float = 2.0,
    seed: int = 0,
    phase: Tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """Seamless periodic 2D ridged multifractal noise in [0, 1] float32 (veins, cracks, bark, stone ridges)."""
    return _fbm_dispatch(size, period, octaves, persistence, lacunarity, seed, mode="ridged", phase=phase)


def turbulence(
    size: SizeLike,
    period: Period2Like = 8,
    octaves: int = 5,
    persistence: float = 0.5,
    lacunarity: float = 2.0,
    seed: int = 0,
    phase: Tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """Seamless periodic 2D billow/turbulence (|noise|) in [0, 1] float32."""
    return _fbm_dispatch(size, period, octaves, persistence, lacunarity, seed, mode="turbulence", phase=phase)


def value_fbm(
    size: SizeLike,
    period: Period2Like = 8,
    octaves: int = 4,
    persistence: float = 0.5,
    lacunarity: float = 2.0,
    seed: int = 0,
    phase: Tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """Seamless periodic 2D value fBm noise in [0, 1] float32 (soft painterly blotches)."""
    return _fbm_dispatch(size, period, octaves, persistence, lacunarity, seed, mode="value", phase=phase)


def _fbm_dispatch(
    size: SizeLike,
    period: Period2Like,
    octaves: int,
    persistence: float,
    lacunarity: float,
    seed: int,
    mode: str,
    phase: Tuple[float, float],
) -> np.ndarray:
    h, w = parse_size(size)
    px, py = _parse_period2(period)
    mcode = _mode_code(mode)
    if _LIB is not None:
        out = np.empty((h, w), dtype=np.float32)
        _LIB.fn_fbm_2d(
            _f32_ptr(out), w, h, px, py,
            int(octaves), float(persistence), float(lacunarity),
            ctypes.c_uint32(seed & 0xFFFFFFFF), mcode,
            float(phase[0]), float(phase[1]),
        )
        return out
    return _np_fbm_2d(h, w, px, py, octaves, persistence, lacunarity, seed, mcode, phase[0], phase[1])


def domain_warp_fbm(
    size: SizeLike,
    period: Period2Like = 8,
    octaves: int = 5,
    persistence: float = 0.5,
    lacunarity: float = 2.0,
    warp_period: Period2Like = 4,
    warp_octaves: int = 3,
    warp_amp: float = 0.12,
    seed: int = 0,
    mode: str = "fbm",
    warp_levels: int = 1,
) -> np.ndarray:
    """
    Seamless periodic 2D domain-warped fBm in [0, 1] float32.

    Supports warp_levels=1 (single warp) or warp_levels=2 (recursive Quilez swirl)
    and mode in {"fbm", "ridged", "turbulence", "value"}.
    """
    h, w = parse_size(size)
    px, py = _parse_period2(period)
    wpx, wpy = _parse_period2(warp_period)
    mcode = _mode_code(mode)
    if _LIB is not None:
        out = np.empty((h, w), dtype=np.float32)
        _LIB.fn_domain_warp_fbm_2d(
            _f32_ptr(out), w, h, px, py,
            int(octaves), float(persistence), float(lacunarity),
            wpx, wpy, int(warp_octaves), float(warp_amp),
            ctypes.c_uint32(seed & 0xFFFFFFFF), mcode, int(warp_levels),
        )
        return out
    # Vectorized NumPy fallback
    u0 = (np.arange(w, dtype=np.float32) / np.float32(w))[None, :]
    v0 = (np.arange(h, dtype=np.float32) / np.float32(h))[:, None]
    wx = (_np_fbm_2d(h, w, wpx, wpy, warp_octaves, 0.5, 2.0, seed + 7919, 0, 0.0, 0.0) - 0.5) * 2.0
    wy = (_np_fbm_2d(h, w, wpx, wpy, warp_octaves, 0.5, 2.0, seed + 15485, 0, 0.0, 0.0) - 0.5) * 2.0
    uw = u0 + warp_amp * wx
    vw = v0 + warp_amp * wy
    return np.clip(0.5 + 0.5 * _np_periodic_grad2(uw, vw, px, py, seed), 0.0, 1.0).astype(np.float32)


# ---------- Periodic 2D Worley / Voronoi Cellular Noise ----------

@dataclass
class VoronoiResult:
    """Outputs from periodic 2D or 3D Worley/Voronoi cellular noise."""

    f1: Optional[np.ndarray]
    f2: Optional[np.ndarray]
    edge: Optional[np.ndarray]
    cell_id: Optional[np.ndarray]

    @property
    def f2_minus_f1(self) -> np.ndarray:
        if self.f1 is None or self.f2 is None:
            raise ValueError("Both f1 and f2 must be computed to access f2_minus_f1")
        return (self.f2 - self.f1).astype(np.float32)


def voronoi(
    size: SizeLike,
    cells: Period2Like = 8,
    jitter: float = 0.85,
    seed: int = 0,
    metric: str = "euclidean",
    warp_amp: float = 0.0,
    warp_period: Period2Like = 4,
    warp_octaves: int = 3,
    need_f1: bool = True,
    need_f2: bool = True,
    need_edge: bool = True,
    need_cell_id: bool = True,
) -> VoronoiResult:
    """
    100% seamless periodic 2D Worley/Voronoi cellular noise.

    For Euclidean metric, `edge` is the exact Quilez perpendicular Voronoi border
    distance (uniform crack/mortar thickness everywhere, unlike naive F2-F1).
    Optional `warp_amp > 0` warps cell boundaries organically while staying periodic.
    """
    h, w = parse_size(size)
    cx, cy = _parse_period2(cells)
    mcode = _metric_code(metric)

    warp_x = None
    warp_y = None
    if warp_amp != 0.0:
        warp_x = fbm((h, w), period=warp_period, octaves=warp_octaves, seed=seed + 11173)
        warp_y = fbm((h, w), period=warp_period, octaves=warp_octaves, seed=seed + 23311)

    if _LIB is not None:
        out_f1 = np.empty((h, w), dtype=np.float32) if need_f1 else None
        out_f2 = np.empty((h, w), dtype=np.float32) if need_f2 else None
        out_edge = np.empty((h, w), dtype=np.float32) if need_edge else None
        out_cid = np.empty((h, w), dtype=np.float32) if need_cell_id else None
        _LIB.fn_worley_2d(
            _f32_ptr(out_f1), _f32_ptr(out_f2), _f32_ptr(out_edge), _f32_ptr(out_cid),
            w, h, cx, cy,
            float(jitter), ctypes.c_uint32(seed & 0xFFFFFFFF), mcode,
            _f32_ptr(warp_x), _f32_ptr(warp_y), float(warp_amp),
        )
        return VoronoiResult(f1=out_f1, f2=out_f2, edge=out_edge, cell_id=out_cid)

    # Vectorized NumPy fallback
    u = np.broadcast_to((np.arange(w, dtype=np.float32) / w)[None, :], (h, w)).copy()
    v = np.broadcast_to((np.arange(h, dtype=np.float32) / h)[:, None], (h, w)).copy()
    if warp_x is not None and warp_y is not None:
        u += (warp_x * 2.0 - 1.0) * warp_amp
        v += (warp_y * 2.0 - 1.0) * warp_amp

    gx, gy = u * cx, v * cy
    ix, iy = np.floor(gx).astype(np.int32), np.floor(gy).astype(np.int32)
    fx, fy = gx - ix, gy - iy

    d1 = np.full((h, w), 1e9, dtype=np.float32)
    d2 = np.full((h, w), 1e9, dtype=np.float32)
    cid = np.zeros((h, w), dtype=np.float32)

    for oy in (-1, 0, 1):
        cy_i = np.mod(iy + oy, cy)
        for ox in (-1, 0, 1):
            cx_i = np.mod(ix + ox, cx)
            h1 = _np_hash2(cx_i, cy_i, seed)
            h2 = _np_hash2(cx_i, cy_i, seed ^ 0x9E3779B9)
            px_f = 0.5 + ((h1 & 0xFFFFFF) / 16777216.0 - 0.5) * jitter
            py_f = 0.5 + ((h2 & 0xFFFFFF) / 16777216.0 - 0.5) * jitter
            rx = ox + px_f - fx
            ry = oy + py_f - fy
            if mcode == 0:
                d = np.sqrt(rx * rx + ry * ry).astype(np.float32)
            elif mcode == 1:
                d = (np.abs(rx) + np.abs(ry)).astype(np.float32)
            elif mcode == 2:
                d = np.maximum(np.abs(rx), np.abs(ry)).astype(np.float32)
            else:
                d = (rx * rx + ry * ry).astype(np.float32)
            m1 = d < d1
            m2 = (~m1) & (d < d2)
            d2 = np.where(m1, d1, np.where(m2, d, d2))
            d1 = np.where(m1, d, d1)
            cid = np.where(m1, ((h1 ^ 0x85EBCA6B) & 0xFFFFFF) / 16777216.0, cid)

    return VoronoiResult(
        f1=d1 if need_f1 else None,
        f2=d2 if need_f2 else None,
        edge=(d2 - d1) if need_edge else None,
        cell_id=cid.astype(np.float32) if need_cell_id else None,
    )


# ---------- 3D Periodic Time-Looping Noise (for Animated Flipbooks) ----------

def fbm_3d_loop(
    size: SizeLike,
    z_norm: float,
    period: Period3Like = (8, 8, 4),
    octaves: int = 4,
    persistence: float = 0.5,
    lacunarity: float = 2.0,
    seed: int = 0,
    mode: str = "fbm",
) -> np.ndarray:
    """
    Evaluate a 2D slice at normalized time `z_norm` in [0, 1) of a 3D periodic
    noise volume. Spatial edges tile seamlessly AND z_norm=0 wraps smoothly into
    z_norm=1 for perfectly looping animated flipbooks.
    """
    h, w = parse_size(size)
    px, py, pz = _parse_period3(period)
    mcode = _mode_code(mode)
    if _LIB is not None:
        out = np.empty((h, w), dtype=np.float32)
        _LIB.fn_fbm_3d_slice(
            _f32_ptr(out), w, h, px, py, pz,
            float(z_norm),
            int(octaves), float(persistence), float(lacunarity),
            ctypes.c_uint32(seed & 0xFFFFFFFF), mcode,
        )
        return out
    # Smooth periodic trigonometric phase blend fallback
    phase_shift = float(z_norm)
    a = _np_fbm_2d(h, w, px, py, octaves, persistence, lacunarity, seed, mcode, phase_shift, 0.0)
    b = _np_fbm_2d(h, w, px, py, octaves, persistence, lacunarity, seed + 997, mcode, -phase_shift, phase_shift)
    w_t = 0.5 + 0.5 * np.cos(2.0 * np.pi * z_norm)
    return (w_t * a + (1.0 - w_t) * b).astype(np.float32)


def worley_3d_loop(
    size: SizeLike,
    z_norm: float,
    cells: Period3Like = (6, 6, 4),
    jitter: float = 0.85,
    seed: int = 0,
    metric: str = "euclidean",
    need_f1: bool = True,
    need_f2: bool = True,
    need_edge: bool = True,
    need_cell_id: bool = True,
) -> VoronoiResult:
    """
    3D periodic Worley/Voronoi slice at time `z_norm` in [0, 1).
    Ideal for looping animated water caustics, boiling magma bubbles, and portal cells.
    """
    h, w = parse_size(size)
    cx, cy, cz = _parse_period3(cells)
    mcode = _metric_code(metric)
    if _LIB is not None:
        out_f1 = np.empty((h, w), dtype=np.float32) if need_f1 else None
        out_f2 = np.empty((h, w), dtype=np.float32) if need_f2 else None
        out_edge = np.empty((h, w), dtype=np.float32) if need_edge else None
        out_cid = np.empty((h, w), dtype=np.float32) if need_cell_id else None
        _LIB.fn_worley_3d_slice(
            _f32_ptr(out_f1), _f32_ptr(out_f2), _f32_ptr(out_edge), _f32_ptr(out_cid),
            w, h, cx, cy, cz,
            float(z_norm), float(jitter), ctypes.c_uint32(seed & 0xFFFFFFFF), mcode,
        )
        return VoronoiResult(f1=out_f1, f2=out_f2, edge=out_edge, cell_id=out_cid)
    return voronoi((h, w), cells=(cx, cy), jitter=jitter, seed=seed, metric=metric,
                   need_f1=need_f1, need_f2=need_f2, need_edge=need_edge, need_cell_id=need_cell_id)


# ---------- Directional Anisotropic Grain (Wood, Bark, Fur, Brushed Metal) ----------

def anisotropic_grain(
    size: SizeLike,
    direction: str = "horizontal",
    freq_along: int = 4,
    freq_across: int = 36,
    warp_amp: float = 0.035,
    octaves: int = 5,
    persistence: float = 0.55,
    seed: int = 0,
    ring_freq: int = 0,
    ring_amp: float = 0.35,
) -> np.ndarray:
    """
    100% seamless directional anisotropic grain in [0, 1] float32.

    - direction="horizontal": grain fibers run along X (planks, brushed metal).
    - direction="vertical": grain fibers run along Y (tree bark, vertical fur, pillars).
    - ring_freq > 0: blends organic warped periodic wood growth rings (cathedral grain).
    """
    h, w = parse_size(size)
    if direction == "horizontal":
        period = (max(1, int(freq_along)), max(1, int(freq_across)))
        warp_period = (max(1, int(freq_along)), max(2, int(freq_across // 4)))
    elif direction == "vertical":
        period = (max(1, int(freq_across)), max(1, int(freq_along)))
        warp_period = (max(2, int(freq_across // 4)), max(1, int(freq_along)))
    else:
        raise ValueError(f"direction must be 'horizontal' or 'vertical', got {direction!r}")

    fibers = domain_warp_fbm(
        (h, w),
        period=period,
        octaves=octaves,
        persistence=persistence,
        lacunarity=2.0,
        warp_period=warp_period,
        warp_octaves=3,
        warp_amp=warp_amp,
        seed=seed,
        mode="fbm",
        warp_levels=1,
    )

    if ring_freq > 0:
        # Periodic warped wood growth rings (guaranteed seamless because ring_freq is integer)
        ring_warp = fbm((h, w), period=(max(2, freq_along), max(2, freq_along * 2)), octaves=3, seed=seed + 4099)
        if direction == "horizontal":
            coord = (np.arange(h, dtype=np.float32) / np.float32(h))[:, None]
        else:
            coord = (np.arange(w, dtype=np.float32) / np.float32(w))[None, :]
        phase_val = coord * np.float32(ring_freq) + (ring_warp - 0.5) * np.float32(2.2)
        rings = 0.5 + 0.5 * np.sin(2.0 * np.pi * phase_val)
        # Sharpen ring boundaries slightly for realistic earlywood/latewood contrast
        rings = np.power(np.clip(rings, 0.0, 1.0), 0.75).astype(np.float32)
        fibers = np.clip((1.0 - ring_amp) * fibers + ring_amp * rings, 0.0, 1.0).astype(np.float32)

    return fibers


# ---------- Seamless Masonry / Brick / Tile / Plank UV Grid ----------

@dataclass
class MasonryResult:
    """Outputs from periodic masonry/brick/plank grid synthesis."""

    height: np.ndarray       # [0, 1] float32 (0 mortar, rounded bevel up to brick face)
    mortar_mask: np.ndarray  # [0, 1] float32 (1 in mortar joint, 0 on brick face)
    bevel_mask: np.ndarray   # [0, 1] float32 (1 along beveled brick edge)
    brick_id: np.ndarray     # [0, 1) float32 deterministic per-brick hash
    local_u: np.ndarray      # [0, 1) float32 U coordinate inside each brick
    local_v: np.ndarray      # [0, 1) float32 V coordinate inside each brick


def masonry_grid(
    size: SizeLike,
    rows: int = 4,
    cols: int = 2,
    stagger: float = 0.5,
    mortar_width: float = 0.06,
    bevel_width: float = 0.08,
    jitter: float = 0.0,
    warp_amp: float = 0.0,
    warp_period: Period2Like = 6,
    seed: int = 0,
) -> MasonryResult:
    """
    100% seamless periodic masonry / stone-brick / plank / tile grid generator.

    Produces equal-pixel-width horizontal and vertical mortar joints, smooth
    rounded bevels, unique per-brick IDs, and per-brick local UVs for directional
    wood plank grain or chiseled stonework.
    """
    h, w = parse_size(size)
    warp_x = None
    warp_y = None
    if warp_amp != 0.0:
        warp_x = fbm((h, w), period=warp_period, octaves=3, seed=seed + 19333)
        warp_y = fbm((h, w), period=warp_period, octaves=3, seed=seed + 29717)

    if _LIB is not None:
        out_h = np.empty((h, w), dtype=np.float32)
        out_m = np.empty((h, w), dtype=np.float32)
        out_b = np.empty((h, w), dtype=np.float32)
        out_id = np.empty((h, w), dtype=np.float32)
        out_lu = np.empty((h, w), dtype=np.float32)
        out_lv = np.empty((h, w), dtype=np.float32)
        _LIB.fn_masonry_grid(
            _f32_ptr(out_h), _f32_ptr(out_m), _f32_ptr(out_b),
            _f32_ptr(out_id), _f32_ptr(out_lu), _f32_ptr(out_lv),
            w, h, int(rows), int(cols),
            float(stagger), float(mortar_width), float(bevel_width), float(jitter),
            ctypes.c_uint32(seed & 0xFFFFFFFF),
            _f32_ptr(warp_x), _f32_ptr(warp_y), float(warp_amp),
        )
        return MasonryResult(
            height=out_h,
            mortar_mask=out_m,
            bevel_mask=out_b,
            brick_id=out_id,
            local_u=out_lu,
            local_v=out_lv,
        )

    # Vectorized NumPy fallback
    u = np.broadcast_to((np.arange(w, dtype=np.float32) / w)[None, :], (h, w)).copy()
    v = np.broadcast_to((np.arange(h, dtype=np.float32) / h)[:, None], (h, w)).copy()
    if warp_x is not None and warp_y is not None:
        u += (warp_x * 2.0 - 1.0) * warp_amp
        v += (warp_y * 2.0 - 1.0) * warp_amp

    vr = v * rows
    ir = np.floor(vr).astype(np.int32)
    lv = (vr - ir).astype(np.float32)
    r_idx = np.mod(ir, rows)

    u_shift = u * cols + r_idx * stagger
    ic = np.floor(u_shift).astype(np.int32)
    lu = (u_shift - ic).astype(np.float32)
    c_idx = np.mod(ic, cols)

    bh = _np_hash2(c_idx, r_idx, seed ^ 0x517CC1B7)
    bid = ((bh & 0xFFFFFF) / 16777216.0).astype(np.float32)
    rh, bw = 1.0 / rows, 1.0 / cols
    unit = min(rh, bw)
    m_half = 0.5 * mortar_width * unit
    b_span = max(bevel_width * unit, 1e-5)
    d_edge = np.minimum(np.minimum(lu, 1.0 - lu) * bw, np.minimum(lv, 1.0 - lv) * rh)
    mortar = 1.0 - smoothstep(m_half - 0.35 / max(w, h), m_half + 0.35 / max(w, h), d_edge)
    bev_t = smoothstep(m_half, m_half + b_span, d_edge)
    height = np.sqrt(np.clip(bev_t, 0.0, 1.0)).astype(np.float32)
    bevel = np.clip((1.0 - mortar) * (1.0 - smoothstep(m_half + b_span * 0.65, m_half + b_span * 1.15, d_edge)), 0.0, 1.0)
    return MasonryResult(height=height, mortar_mask=mortar, bevel_mask=bevel, brick_id=bid, local_u=lu, local_v=lv)


# ---------- Seamless Woven Fabric / Wool / Carpet Pattern ----------

def weave_pattern(
    size: SizeLike,
    threads_x: int = 24,
    threads_y: int = 24,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    100% seamless woven textile pattern (ideal for wool, carpet, beds, banners, fabric).

    Returns (height, warp_over_mask, thread_id) each float32 (H, W) in [0, 1].
    """
    h, w = parse_size(size)
    tx = max(2, int(threads_x) // 2 * 2)  # even for clean alternating weave period
    ty = max(2, int(threads_y) // 2 * 2)

    u = (np.arange(w, dtype=np.float32) / np.float32(w))[None, :]
    v = (np.arange(h, dtype=np.float32) / np.float32(h))[:, None]

    # Subtle organic yarn waviness
    jitter_u = (fbm((h, w), period=(tx // 2, ty // 2), octaves=2, seed=seed + 31) - 0.5) * (0.18 / tx)
    jitter_v = (fbm((h, w), period=(tx // 2, ty // 2), octaves=2, seed=seed + 67) - 0.5) * (0.18 / ty)

    gx = (u + jitter_u) * tx
    gy = (v + jitter_v) * ty
    ix = np.mod(np.floor(gx).astype(np.int32), tx)
    iy = np.mod(np.floor(gy).astype(np.int32), ty)
    fx = gx - np.floor(gx)
    fy = gy - np.floor(gy)

    parity = ((ix + iy) & 1).astype(np.float32)

    # Rounded cylindrical thread cross-section
    arch_x = np.sin(np.pi * fx)
    arch_y = np.sin(np.pi * fy)
    # Over-under elevation modulation
    h_warp = arch_x * (0.65 + 0.35 * np.sin(np.pi * fy))
    h_weft = arch_y * (0.65 + 0.35 * np.sin(np.pi * fx))

    height = np.where(parity > 0.5, np.maximum(h_warp, h_weft * 0.45), np.maximum(h_weft, h_warp * 0.45))
    # Fine fuzzy wool fibers
    fuzz = fbm((h, w), period=(tx * 3, ty * 3), octaves=3, seed=seed + 199)
    height = np.clip(height * 0.85 + fuzz * 0.15, 0.0, 1.0).astype(np.float32)

    tid_h = np.where(parity > 0.5, _np_hash2(ix, np.zeros_like(iy), seed), _np_hash2(np.zeros_like(ix), iy, seed + 5))
    thread_id = ((tid_h & 0xFFFFFF) / 16777216.0).astype(np.float32)
    return height, parity, thread_id
