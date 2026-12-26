"""
pbr_renderer.py - Physically-Based 3D Isometric Cube & Material Renderer for
Vibrant Ultra showcase previews and pack_icon.png.

Reads actual generated Bedrock textures (Albedo + DirectX -Y Normal + MER/MERS)
from /home/antigravity/vibrant_ultra_pack/pack/ and evaluates real GGX specular,
metallic Fresnel, Lambert diffuse, hemisphere sky bounce, subsurface warmth,
and Gaussian HDR emissive bloom.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

PACK_ROOT = Path("/home/antigravity/vibrant_ultra_pack/pack")

FONT_BOLD_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REG_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_MONO_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"


def get_font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont:
    path = FONT_MONO_PATH if mono else (FONT_BOLD_PATH if bold else FONT_REG_PATH)
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()


@dataclass
class LoadedPBR:
    albedo: np.ndarray      # (H, W, 3) float32 [0, 1] linear-ish sRGB
    alpha: np.ndarray       # (H, W) float32 [0, 1]
    normal: np.ndarray      # (H, W, 3) float32 [-1, 1] tangent space (DirectX: +X right, -Y down, +Z out)
    metallic: np.ndarray    # (H, W) float32 [0, 1]
    emissive: np.ndarray    # (H, W) float32 [0, 1]
    roughness: np.ndarray   # (H, W) float32 [0, 1]
    subsurface: np.ndarray  # (H, W) float32 [0, 1]


def _extract_first_frame(arr: np.ndarray) -> np.ndarray:
    """If vertical flipbook strip (H >= 2*W and H % W == 0), crop first square frame."""
    h, w = arr.shape[:2]
    if h >= 2 * w and h % w == 0:
        return arr[:w, :w]
    return arr


def _resize_f32_rgb(arr: np.ndarray, size: int) -> np.ndarray:
    u8 = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
    out = np.asarray(Image.fromarray(u8, mode="RGB").resize((size, size), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    return out


def _resize_f32_l(arr: np.ndarray, size: int) -> np.ndarray:
    u8 = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
    out = np.asarray(Image.fromarray(u8, mode="L").resize((size, size), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    return out


def load_block_pbr(
    rel_stem: str,
    root: Path = PACK_ROOT,
    size: int = 256,
    biome_tint: Optional[Tuple[int, int, int]] = None,
    grass_side_tint: Optional[Tuple[int, int, int]] = None,
    frame_index: int = 0,
) -> LoadedPBR:
    """
    Load Albedo + Normal + MER/MERS for a texture stem like 'textures/blocks/stone'
    at target working resolution `size x size`.

    Handles:
      - Flipbook strips (extracts frame `frame_index`)
      - `biome_tint`: multiplies grayscale RGB by biome color (for grass_top, leaves, water)
      - `grass_side_tint`: composites Bedrock grass_side overlay (alpha=0 dirt RGB preserved,
        alpha=255 grayscale grass tinted by `grass_side_tint`)
    """
    stem_p = root / rel_stem
    col_p = stem_p.with_suffix(".png")
    im = Image.open(col_p).convert("RGBA")
    rgba_raw = np.asarray(im, dtype=np.uint8)
    h0, w0 = rgba_raw.shape[:2]
    if h0 >= 2 * w0 and h0 % w0 == 0:
        nf = h0 // w0
        fi = frame_index % nf
        rgba_raw = rgba_raw[fi * w0 : (fi + 1) * w0, :w0]

    # Resize RGB and A independently (zero premultiply!)
    rgb_rs = np.asarray(Image.fromarray(rgba_raw[..., :3], mode="RGB").resize((size, size), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    a_rs = np.asarray(Image.fromarray(rgba_raw[..., 3], mode="L").resize((size, size), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0

    if grass_side_tint is not None:
        tint_f = np.array(grass_side_tint, dtype=np.float32) / 255.0
        # alpha=1 pixels get tinted grass; alpha=0 pixels keep full untinted brown dirt!
        mask = a_rs[..., None]
        rgb_rs = rgb_rs * (1.0 - mask) + (rgb_rs * tint_f) * mask
        a_rs = np.ones((size, size), dtype=np.float32)
    elif biome_tint is not None:
        tint_f = np.array(biome_tint, dtype=np.float32) / 255.0
        rgb_rs = np.clip(rgb_rs * tint_f, 0.0, 1.0)

    # Load texture_set.json if present for MER/MERS & Normal
    ts_p = stem_p.parent / f"{stem_p.name}.texture_set.json"
    met = np.zeros((size, size), dtype=np.float32)
    emi = np.zeros((size, size), dtype=np.float32)
    rgh = np.full((size, size), 0.78, dtype=np.float32)
    sub = np.zeros((size, size), dtype=np.float32)
    nrm = np.zeros((size, size, 3), dtype=np.float32)
    nrm[..., 2] = 1.0

    if ts_p.exists():
        ts = json.loads(ts_p.read_text(encoding="utf-8")).get("minecraft:texture_set", {})
        mer_ref = ts.get("metalness_emissive_roughness_subsurface") or ts.get("metalness_emissive_roughness")
        is_mers = "metalness_emissive_roughness_subsurface" in ts
        if isinstance(mer_ref, list):
            met.fill(mer_ref[0] / 255.0)
            emi.fill(mer_ref[1] / 255.0)
            rgh.fill(mer_ref[2] / 255.0)
            if len(mer_ref) >= 4:
                sub.fill(mer_ref[3] / 255.0)
        elif isinstance(mer_ref, str):
            mp = ts_p.parent / f"{mer_ref}.png"
            if mp.exists():
                m_raw = np.asarray(Image.open(mp).convert("RGBA" if is_mers else "RGB"), dtype=np.uint8)
                mh0, mw0 = m_raw.shape[:2]
                if mh0 >= 2 * mw0 and mh0 % mw0 == 0:
                    fi = frame_index % (mh0 // mw0)
                    m_raw = m_raw[fi * mw0 : (fi + 1) * mw0, :mw0]
                m_rgb = np.asarray(Image.fromarray(m_raw[..., :3], mode="RGB").resize((size, size), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
                met = m_rgb[..., 0]
                emi = m_rgb[..., 1]
                rgh = m_rgb[..., 2]
                if is_mers and m_raw.shape[2] == 4:
                    sub = np.asarray(Image.fromarray(m_raw[..., 3], mode="L").resize((size, size), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0

        nrm_ref = ts.get("normal")
        if isinstance(nrm_ref, str):
            np_p = ts_p.parent / f"{nrm_ref}.png"
            if np_p.exists():
                n_raw = np.asarray(Image.open(np_p).convert("RGB"), dtype=np.uint8)
                nh0, nw0 = n_raw.shape[:2]
                if nh0 >= 2 * nw0 and nh0 % nw0 == 0:
                    fi = frame_index % (nh0 // nw0)
                    n_raw = n_raw[fi * nw0 : (fi + 1) * nw0, :nw0]
                n_rs = np.asarray(Image.fromarray(n_raw, mode="RGB").resize((size, size), Image.Resampling.LANCZOS), dtype=np.float32)
                nv = (n_rs - 127.5) / 127.5
                nv[..., 2] = np.maximum(nv[..., 2], 0.08)
                nv /= np.maximum(np.linalg.norm(nv, axis=-1, keepdims=True), 1e-6)
                nrm = nv

    return LoadedPBR(
        albedo=rgb_rs.astype(np.float32),
        alpha=a_rs.astype(np.float32),
        normal=nrm.astype(np.float32),
        metallic=met.astype(np.float32),
        emissive=emi.astype(np.float32),
        roughness=rgh.astype(np.float32),
        subsurface=sub.astype(np.float32),
    )


def shade_pbr_face(
    mat: LoadedPBR,
    tangent: Tuple[float, float, float],
    bitangent: Tuple[float, float, float],
    face_normal: Tuple[float, float, float],
    light_dir: Tuple[float, float, float] = (0.52, 0.78, 0.35),
    view_dir: Tuple[float, float, float] = (0.577, 0.577, 0.577),
    sun_color: Tuple[float, float, float] = (1.18, 1.10, 0.96),
    sky_color: Tuple[float, float, float] = (0.42, 0.58, 0.82),
    ground_color: Tuple[float, float, float] = (0.20, 0.18, 0.16),
    face_ao: float = 1.0,
    emissive_boost: float = 0.88,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Evaluate GGX PBR shading on a single cube face.
    Returns (ldr_rgb_u8, emissive_hdr_f32) so caller can composite soft bloom halo.
    """
    T = np.array(tangent, dtype=np.float32)
    B = np.array(bitangent, dtype=np.float32)
    N0 = np.array(face_normal, dtype=np.float32)

    L = np.array(light_dir, dtype=np.float32)
    L /= np.linalg.norm(L)
    V = np.array(view_dir, dtype=np.float32)
    V /= np.linalg.norm(V)
    H = L + V
    H /= np.linalg.norm(H)

    # World normal from DirectX tangent space (nx along +T, ny along +B [image down], nz along +N0)
    N = (
        mat.normal[..., 0:1] * T[None, None, :]
        + mat.normal[..., 1:2] * B[None, None, :]
        + mat.normal[..., 2:3] * N0[None, None, :]
    )
    N /= np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-6)

    # Convert sRGB albedo to linear light
    albedo_lin = np.power(np.clip(mat.albedo, 0.0, 1.0), 2.2)

    ndotl = np.clip(np.sum(N * L[None, None, :], axis=-1), 0.0, 1.0)
    ndotv = np.clip(np.sum(N * V[None, None, :], axis=-1), 0.04, 1.0)
    ndoth = np.clip(np.sum(N * H[None, None, :], axis=-1), 0.0, 1.0)
    vdoth = np.clip(np.sum(V * H), 0.0, 1.0)

    # GGX specular microfacet BRDF
    rgh = np.clip(mat.roughness, 0.06, 0.98)
    a = rgh * rgh
    a2 = a * a
    denom = (ndoth * ndoth) * (a2 - 1.0) + 1.0
    D = a2 / np.maximum(np.pi * denom * denom, 1e-5)

    k = ((rgh + 1.0) ** 2) / 8.0
    g_v = ndotv / (ndotv * (1.0 - k) + k)
    g_l = ndotl / (ndotl * (1.0 - k) + k)
    G = g_v * g_l

    m = mat.metallic[..., None]
    f0 = 0.04 * (1.0 - m) + albedo_lin * m
    F = f0 + (1.0 - f0) * ((1.0 - vdoth) ** 5)

    spec = (D[..., None] * G[..., None] * F) / np.maximum(4.0 * ndotv[..., None] * ndotl[..., None] + 0.05, 0.05)
    # Clamp extreme specular spikes gently so highlights stay crisp & filmic
    spec = np.minimum(spec, 3.2)

    kd = (1.0 - F) * (1.0 - m)
    sun_c = np.array(sun_color, dtype=np.float32)[None, None, :]
    sky_c = np.array(sky_color, dtype=np.float32)[None, None, :]
    gnd_c = np.array(ground_color, dtype=np.float32)[None, None, :]

    # Direct sun diffuse + GGX specular
    direct = (kd * albedo_lin / np.pi * 2.5 + spec * 0.85) * sun_c * ndotl[..., None]

    # Hemisphere sky/ground IBL ambient + specular env reflection for metals/glossy blocks
    hemi_w = np.clip(0.5 * (N[..., 1:2] + 1.0), 0.0, 1.0)
    env_col = gnd_c * (1.0 - hemi_w) + sky_c * hemi_w
    # Specular IBL reflection vector
    R_vec = 2.0 * np.sum(N * V[None, None, :], axis=-1, keepdims=True) * N - V[None, None, :]
    r_up = np.clip(0.5 * (R_vec[..., 1:2] + 1.0), 0.0, 1.0)
    spec_env = (gnd_c * (1.0 - r_up) + (sky_c * 1.35 + sun_c * 0.25) * r_up) * (1.0 - rgh[..., None] * 0.72)

    f_env = f0 + (np.maximum(1.0 - rgh[..., None], f0) - f0) * ((1.0 - ndotv[..., None]) ** 5)
    ambient = (kd * albedo_lin * env_col * 0.92 + f_env * spec_env * (0.65 + 0.75 * m)) * face_ao

    # Subsurface scattering warm translucent wrap
    sss_wrap = np.clip((np.sum(N * L[None, None, :], axis=-1) + 0.55) / 1.55, 0.0, 1.0)
    sss = mat.subsurface[..., None] * albedo_lin * sun_c * sss_wrap[..., None] * 0.42

    # Emissive self-illumination
    emi_hdr = mat.emissive[..., None] * albedo_lin * emissive_boost

    hdr = direct + ambient + sss + emi_hdr
    # Filmic ACES-like tone map (preserves rich vibrant color saturation!)
    mapped = (hdr * (2.51 * hdr + 0.03)) / (hdr * (2.43 * hdr + 0.59) + 0.14)
    srgb = np.power(np.clip(mapped, 0.0, 1.0), 1.0 / 2.2)
    return np.clip(np.rint(srgb * 255.0), 0, 255).astype(np.uint8), emi_hdr.astype(np.float32)


def _solve_affine(src_pts: list[Tuple[float, float]], dst_pts: list[Tuple[float, float]]) -> Tuple[float, ...]:
    """Solve 6-coeff PIL Image.Transform.AFFINE mapping dst (x, y) -> src (u, v)."""
    # PIL AFFINE takes inverse matrix: src = a*dst_x + b*dst_y + c, d*dst_x + e*dst_y + f
    A = []
    rhs_u = []
    rhs_v = []
    for (u, v), (x, y) in zip(src_pts, dst_pts):
        A.append([x, y, 1.0])
        rhs_u.append(u)
        rhs_v.append(v)
    M = np.array(A, dtype=np.float64)
    abc = np.linalg.solve(M, np.array(rhs_u, dtype=np.float64))
    def_ = np.linalg.solve(M, np.array(rhs_v, dtype=np.float64))
    return (abc[0], abc[1], abc[2], def_[0], def_[1], def_[2])


def render_iso_cube(
    top: LoadedPBR,
    left: LoadedPBR,
    right: LoadedPBR,
    out_size: int = 220,
    light_dir: Tuple[float, float, float] = (0.50, 0.80, 0.32),
    sun_color: Tuple[float, float, float] = (1.18, 1.10, 0.96),
    sky_color: Tuple[float, float, float] = (0.42, 0.58, 0.82),
    ground_color: Tuple[float, float, float] = (0.20, 0.18, 0.16),
    add_bloom: bool = True,
) -> Image.Image:
    """
    Render a razor-sharp 2x-supersampled 3D isometric PBR-lit Minecraft cube
    (RGBA with crisp edges + optional emissive bloom halo!).
    """
    ss = 2
    W = out_size * ss
    H = out_size * ss

    # Isometric hexagon vertices centered inside (W, H) with margin for glow
    cx = W * 0.5
    cy = H * 0.5
    rad = W * 0.415
    dx = rad * 0.8660254  # cos(30 deg)
    dy = rad * 0.5000000  # sin(30 deg)

    p_top = (cx, cy - rad)
    p_tl = (cx - dx, cy - dy)
    p_tr = (cx + dx, cy - dy)
    p_mid = (cx, cy)
    p_bl = (cx - dx, cy + dy)
    p_br = (cx + dx, cy + dy)
    p_bot = (cx, cy + rad)

    # Shade all 3 faces with exact world-space TBN bases!
    # Top face (+Y): u goes toward +X (tr), v goes toward +Z (mid from tl)
    top_rgb, top_emi = shade_pbr_face(
        top, tangent=(1, 0, 0), bitangent=(0, 0, 1), face_normal=(0, 1, 0),
        light_dir=light_dir, sun_color=sun_color, sky_color=sky_color, ground_color=ground_color, face_ao=1.05,
    )
    # Left face (+Z front-left): u goes +X (tl->mid), v goes -Y (down)
    left_rgb, left_emi = shade_pbr_face(
        left, tangent=(1, 0, 0), bitangent=(0, -1, 0), face_normal=(0, 0, 1),
        light_dir=light_dir, sun_color=sun_color, sky_color=sky_color, ground_color=ground_color, face_ao=0.88,
    )
    # Right face (+X front-right): u goes -Z (mid->tr), v goes -Y (down)
    right_rgb, right_emi = shade_pbr_face(
        right, tangent=(0, 0, -1), bitangent=(0, -1, 0), face_normal=(1, 0, 0),
        light_dir=light_dir, sun_color=sun_color, sky_color=sky_color, ground_color=ground_color, face_ao=0.72,
    )

    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    emi_canvas = np.zeros((H, W, 3), dtype=np.float32)

    def _warp_face(rgb_u8: np.ndarray, alpha_f: np.ndarray, emi_f: np.ndarray, quad_dst: list[Tuple[float, float]]) -> None:
        fh, fw = rgb_u8.shape[:2]
        # 3 corners (TL, TR, BL) define exact affine map for parallelogram face!
        coeffs = _solve_affine(
            [(0.0, 0.0), (fw - 1.0, 0.0), (0.0, fh - 1.0)],
            [quad_dst[0], quad_dst[1], quad_dst[3]],
        )
        warped_rgb = Image.fromarray(rgb_u8, mode="RGB").transform((W, H), Image.Transform.AFFINE, coeffs, Image.Resampling.BICUBIC)
        # Mask polygon cleanly
        poly_mask = Image.new("L", (W, H), 0)
        ImageDraw.Draw(poly_mask).polygon(quad_dst, fill=255)
        if float(alpha_f.min()) < 0.99:
            a_u8 = np.clip(np.rint(alpha_f * 255.0), 0, 255).astype(np.uint8)
            warped_a = Image.fromarray(a_u8, mode="L").transform((W, H), Image.Transform.AFFINE, coeffs, Image.Resampling.BILINEAR)
            pm_np = np.minimum(np.asarray(poly_mask, dtype=np.uint8), np.asarray(warped_a, dtype=np.uint8))
            poly_mask = Image.fromarray(pm_np, mode="L")
        face_rgba = warped_rgb.convert("RGBA")
        face_rgba.putalpha(poly_mask)
        canvas.alpha_composite(face_rgba)

        if add_bloom and float(emi_f.max()) > 0.08:
            e_u8 = np.clip(np.rint(emi_f * 180.0), 0, 255).astype(np.uint8)
            we = Image.fromarray(e_u8, mode="RGB").transform((W, H), Image.Transform.AFFINE, coeffs, Image.Resampling.BILINEAR)
            pm_f = (np.asarray(poly_mask, dtype=np.float32) / 255.0)[..., None]
            emi_canvas[:] = np.maximum(emi_canvas, (np.asarray(we, dtype=np.float32) / 255.0) * pm_f)

    # Top quad: [top, tr, mid, tl] -> wait: TL=p_top, TR=p_tr, BR=p_mid, BL=p_tl
    _warp_face(top_rgb, top.alpha, top_emi, [p_top, p_tr, p_mid, p_tl])
    # Left quad: TL=p_tl, TR=p_mid, BR=p_bot, BL=p_bl
    _warp_face(left_rgb, left.alpha, left_emi, [p_tl, p_mid, p_bot, p_bl])
    # Right quad: TL=p_mid, TR=p_tr, BR=p_br, BL=p_bot
    _warp_face(right_rgb, right.alpha, right_emi, [p_mid, p_tr, p_br, p_bot])

    # Crisp subtle edge specular rim along top cube ridges
    draw = ImageDraw.Draw(canvas)
    draw.line([p_tl, p_mid, p_tr], fill=(255, 255, 255, 42), width=ss)
    draw.line([p_mid, p_bot], fill=(0, 0, 0, 48), width=ss)

    # Composite soft Gaussian HDR emissive bloom halo
    if add_bloom and float(emi_canvas.max()) > 0.08:
        glow = ndimage.gaussian_filter(emi_canvas, sigma=(out_size * 0.085, out_size * 0.085, 0.0))
        c_np = np.asarray(canvas, dtype=np.float32)
        c_np[..., :3] = np.clip(c_np[..., :3] + glow * 165.0, 0.0, 255.0)
        # Allow soft glow slightly beyond cube silhouette
        g_alpha = np.clip(np.max(glow, axis=-1) * 195.0, 0.0, 255.0)
        c_np[..., 3] = np.maximum(c_np[..., 3], g_alpha)
        canvas = Image.fromarray(np.rint(c_np).astype(np.uint8), mode="RGBA")

    return canvas.resize((out_size, out_size), Image.Resampling.LANCZOS)


def render_flat_pbr_tile(
    mat: LoadedPBR,
    out_size: int = 220,
    light_dir: Tuple[float, float, float] = (0.45, 0.45, 0.77),
    sun_color: Tuple[float, float, float] = (1.16, 1.10, 0.98),
    sky_color: Tuple[float, float, float] = (0.42, 0.56, 0.78),
) -> Image.Image:
    """Render a flat PBR-lit square material preview with HDR emissive bloom."""
    rgb, emi = shade_pbr_face(
        mat, tangent=(1, 0, 0), bitangent=(0, -1, 0), face_normal=(0, 0, 1),
        light_dir=light_dir, view_dir=(0, 0, 1),
        sun_color=sun_color, sky_color=sky_color, ground_color=(0.24, 0.22, 0.20),
    )
    if float(emi.max()) > 0.08:
        glow = ndimage.gaussian_filter(np.clip(emi, 0.0, 2.0), sigma=(6.0, 6.0, 0.0))
        rgb = np.clip(np.rint(rgb.astype(np.float32) + glow * 75.0), 0, 255).astype(np.uint8)
    im = Image.fromarray(rgb, mode="RGB")
    if im.size != (out_size, out_size):
        im = im.resize((out_size, out_size), Image.Resampling.LANCZOS)
    return im
