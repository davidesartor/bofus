"""Ray-traced nested strata {0} ⊂ M^1 ⊂ M^2 ⊂ M^3, coloured like the VLSE mosaic.

usage: python make_strata_fig.py <out.png>   (also writes <out>_m0.png ... <out>_m3.png legend icons)
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb

MAROON, DARK, GOLD, ORANGE = "#840028", "#3B0012", "#FFC72C", "#C25E00"
cmap = LinearSegmentedColormap.from_list(
    "mg", [DARK, MAROON, "#D9536F", "#F7C2A0", "#FFF4D6"]
)
ELEV, AZIM = np.deg2rad(45), np.deg2rad(-60)
BALL_EXTENT = (-1.12, 1.12, -1.45, 1.12)
MAIN_CM, PX_PER_CM = 9.0, 1100 / 9.0
MARCH_STEPS = 60
FLOOR_Z, PATCH, SLAB = -1.08, 0.6, 0.35
GRID_DEG, GRID_W = 30, 0.008
CURVE_W, POINT_R, RING_W, CURVE_T0 = 0.011, 0.045, 0.011, 0.1
ALL = {"shadow", "ball", "patch", "curve", "point"}

camera = np.array(
    [np.cos(ELEV) * np.cos(AZIM), np.cos(ELEV) * np.sin(AZIM), np.sin(ELEV)]
)
right = np.array([-np.sin(AZIM), np.cos(AZIM), 0.0])
up = np.cross(camera, right)
to_light = np.array([-0.3, -0.45, 1.0]) / np.linalg.norm([-0.3, -0.45, 1.0])


def height(x, y):
    return 0.2 * np.sin(2.8 * x) * np.cos(2.2 * y) + 0.15 * x * y


def height_grad(x, y):
    hx = 0.56 * np.cos(2.8 * x) * np.cos(2.2 * y) + 0.15 * y
    hy = -0.44 * np.sin(2.8 * x) * np.sin(2.2 * y) + 0.15 * x
    return hx, hy


def curve(t):
    return 0.5 * t, 0.22 * np.sin(2.8 * t) - 0.05


def dot(v, w):
    return v[0] * w[0] + v[1] * w[1] + v[2] * w[2]


def lit(base_rgb, normal, ambient=0.45):
    """Lambert shading of a cmap colour."""
    diffuse = np.clip(dot(normal, to_light), 0, 1)[..., None]
    return np.clip(base_rgb * (ambient + (1 - ambient) * diffuse), 0, 1)


def screen(points):
    """World points (..., 3) -> screen u, v and ray depth t."""
    return points @ right, points @ up, 3 - points @ camera


def on_patch(xy):
    return np.stack([xy[:, 0], xy[:, 1], height(xy[:, 0], xy[:, 1])], axis=-1)


def over(dst_rgb, dst_a, src_rgb, src_a):
    """Composite src over dst (straight alpha)."""
    out_a = src_a + dst_a * (1 - src_a)
    out_rgb = (
        src_rgb * src_a[..., None] + dst_rgb * (dst_a * (1 - src_a))[..., None]
    ) / np.maximum(out_a, 1e-6)[..., None]
    return out_rgb, out_a


def band(distance, width, soft=0.004):
    """1 inside a line of half-width `width`, smooth falloff outside."""
    return np.clip((width + soft - distance) / (2 * soft), 0, 1)


def graticule(p, line_w):
    """Strength of the latitude/longitude lines at unit-sphere points p."""
    step = np.deg2rad(GRID_DEG)
    lat = np.arcsin(np.clip(p[2], -1, 1))
    lon = np.arctan2(p[1], p[0])
    d_lat = np.abs((lat + step / 2) % step - step / 2)
    d_lon = np.abs((lon + step / 2) % step - step / 2) * np.cos(lat)
    return np.maximum(band(d_lat, line_w / 2), band(d_lon, line_w / 2))


def render(extent, width_cm, layers, out):
    """Ray-trace the chosen layers over a screen extent shown at width_cm on the poster."""
    # line widths keep their main-figure size on paper
    s = (extent[1] - extent[0]) / width_cm * MAIN_CM / (BALL_EXTENT[1] - BALL_EXTENT[0])
    nu = round(width_cm * PX_PER_CM * max(1.0, 1 / s))
    aspect = (extent[3] - extent[2]) / (extent[1] - extent[0])
    nv = round(nu * aspect)
    soft = 0.6 * (extent[1] - extent[0]) / nu

    # orthographic rays, one per pixel
    su, sv = np.meshgrid(
        np.linspace(extent[0], extent[1], nu), np.linspace(extent[3], extent[2], nv)
    )
    origin = [su * right[i] + sv * up[i] + 3 * camera[i] for i in range(3)]
    rho2 = su**2 + sv**2
    in_ball = rho2 < 1
    rgb, alpha = np.zeros((nv, nu, 3)), np.zeros((nv, nu))
    maroon = np.broadcast_to(to_rgb(MAROON), rgb.shape)

    # contact shadow on a floor below the ball
    if "shadow" in layers:
        t_floor = (origin[2] - FLOOR_Z) / camera[2]
        floor = [origin[i] - t_floor * camera[i] for i in range(3)]
        shadow_dir = np.array([0.1, 0.15, 1.0]) / np.linalg.norm([0.1, 0.15, 1.0])
        miss = np.sqrt(
            np.clip(dot(floor, floor) - dot(floor, shadow_dir) ** 2, 0, None)
        )
        shadow_a = 0.3 * np.clip((1.0 - miss) / 0.5, 0, 1) ** 2 * ~in_ball
        rgb, alpha = over(rgb, alpha, np.zeros_like(rgb) + 0.25, shadow_a)

    # M^3: inner back wall of the ball, with faint graticule
    half_chord = np.sqrt(np.clip(1 - rho2, 0, None))
    t_front, t_back = 3 - half_chord, 3 + half_chord
    if "ball" in layers:
        back = [origin[i] - t_back * camera[i] for i in range(3)]
        back_rgb = lit(
            cmap(0.88 - 0.12 * (back[2] + 1) / 2)[..., :3],
            [-c for c in back],
            ambient=0.85,
        )
        rgb, alpha = over(rgb, alpha, back_rgb, in_ball.astype(float))
        rgb, alpha = over(
            rgb, alpha, maroon, 0.1 * graticule(back, GRID_W * s) * in_ball
        )

    if layers & {"patch", "curve", "point"}:
        # M^2: march rays through the slab holding the patch, for its first crossing
        idx = np.flatnonzero(in_ball)
        o = [c.ravel()[idx].astype(np.float32) for c in origin]
        t_lo = np.maximum(t_front.ravel()[idx], (o[2] - SLAB) / camera[2])
        t_hi = np.minimum(t_back.ravel()[idx], (o[2] + SLAB) / camera[2])
        t_first = np.full(idx.size, np.inf, dtype=np.float32)
        prev_f, prev_t = None, None
        for k in range(MARCH_STEPS):
            t = t_lo + (t_hi - t_lo) * k / (MARCH_STEPS - 1)
            x, y, z = (o[i] - t * camera[i] for i in range(3))
            f = z - height(x, y)
            if prev_f is not None:
                crossed = (np.sign(f) != np.sign(prev_f)) & np.isinf(t_first)
                t_cross = prev_t + (t - prev_t) * prev_f / np.where(
                    crossed, prev_f - f, 1
                )
                cx_, cy_ = (o[i] - t_cross * camera[i] for i in range(2))
                crossed &= (np.abs(cx_) < PATCH) & (np.abs(cy_) < PATCH)
                t_first = np.where(crossed, t_cross, t_first)
            prev_f, prev_t = f, t
        t_sheet = np.full(su.shape, np.inf)
        t_sheet.ravel()[idx] = t_first
        hit = np.isfinite(t_sheet)
        t_hit = np.where(hit, t_sheet, 3)
        sx, sy, _ = (origin[i] - t_hit * camera[i] for i in range(3))
        hx, hy = height_grad(sx, sy)
        norm = np.sqrt(hx**2 + hy**2 + 1)
        normal = [-hx / norm, -hy / norm, 1 / norm]
        underside = dot(normal, camera) < 0
        normal = [np.where(underside, -c, c) for c in normal]
        h_range = 0.2 + 0.15 * PATCH**2
        tone = (
            0.12
            + 0.78 * np.clip((height(sx, sy) + h_range) / (2 * h_range), 0, 1) ** 0.8
        )
        sheet_rgb = lit(cmap(np.clip(tone - 0.12 * underside, 0, 1))[..., :3], normal)
        sheet_a = hit * float("patch" in layers)

        def screen_distance(xy):
            """Screen distance to the nearest visible sample of patch points xy."""
            u, v, depth = screen(on_patch(xy))
            best = np.full(sx.shape, np.inf)
            for uk, vk, tk in zip(u, v, depth):
                d = np.hypot(su - uk, sv - vk)
                best = np.where((d < best) & (t_sheet > tk - 0.1), d, best)
            return best

        # paint the patch border, the M^1 curve and the {0} point at a constant screen width
        paint = []
        if "patch" in layers:
            edge = PATCH - np.maximum(np.abs(sx), np.abs(sy))
            paint.append((DARK, band(edge, 0.006 * s, soft)))
        if "curve" in layers:
            curve_xy = np.stack(curve(np.linspace(-1, 1, 300)), axis=-1)
            paint.append((DARK, band(screen_distance(curve_xy), CURVE_W * s, soft)))
        if "point" in layers:
            to_point = screen_distance(np.array([curve(CURVE_T0)]))
            paint.append((ORANGE, band(to_point, POINT_R * s, soft)))
            paint.append((GOLD, band(to_point, (POINT_R - RING_W) * s, soft)))
        for colour, weight in paint:
            shade = lit(
                np.broadcast_to(to_rgb(colour), sheet_rgb.shape), normal, ambient=0.6
            )
            sheet_rgb = sheet_rgb + (shade - sheet_rgb) * weight[..., None]
            sheet_a = np.maximum(sheet_a, weight * hit)
        rgb, alpha = over(rgb, alpha, sheet_rgb, sheet_a)

    # M^3: glass front shell, more opaque at grazing angles, with graticule
    if "ball" in layers:
        front = [origin[i] - t_front * camera[i] for i in range(3)]
        grazing = 1 - np.clip(dot(front, camera), 0, 1)
        glass_a = (0.06 + 0.7 * grazing**3) * in_ball
        glass_rgb = lit(cmap(0.5 + 0.3 * (front[2] + 1) / 2)[..., :3], front)
        rgb, alpha = over(rgb, alpha, glass_rgb, glass_a)
        rgb, alpha = over(
            rgb, alpha, maroon, 0.16 * graticule(front, GRID_W * s) * in_ball
        )

    fig = plt.figure(figsize=(nu / 300, nv / 300))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(
        np.concatenate([rgb, alpha[..., None]], axis=-1),
        extent=extent,
        interpolation="lanczos",
    )
    if "ball" in layers:
        circle_lw = nu * 2.54 / (300 * width_cm)
        ax.add_patch(
            plt.Circle((0, 0), 1, fill=False, color=MAROON, lw=circle_lw, alpha=0.8)
        )
    ax.set(xlim=extent[:2], ylim=extent[2:])
    ax.set_axis_off()
    fig.savefig(out, dpi=300, transparent=True)
    plt.close(fig)


def bbox(points, pad):
    """Screen extent around world points, padded."""
    u, v, _ = screen(points)
    return (u.min() - pad, u.max() + pad, v.min() - pad, v.max() + pad)


out = Path(sys.argv[1])
render(BALL_EXTENT, MAIN_CM, ALL, out)

# legend icons, each stratum on its own; widths in cm must match \NestFig in poster.tex
rim_t = np.linspace(-PATCH, PATCH, 200)
patch_rim = np.concatenate(
    [np.stack([rim_t, np.full_like(rim_t, c)], axis=-1) for c in (-PATCH, PATCH)]
    + [np.stack([np.full_like(rim_t, c), rim_t], axis=-1) for c in (-PATCH, PATCH)]
)
curve_pts = np.stack(curve(np.linspace(-1, 1, 300)), axis=-1)
point_pt = np.array([curve(CURVE_T0)])
icons = {
    "m0": (bbox(on_patch(point_pt), 0.07), 0.45, {"point"}),
    "m1": (bbox(on_patch(curve_pts), 0.04), 1.8, {"curve"}),
    "m2": (bbox(on_patch(patch_rim), 0.03), 1.8, {"patch"}),
    "m3": ((-1.05, 1.05, -1.05, 1.05), 1.3, {"ball"}),
}
for name, (extent, width_cm, layers) in icons.items():
    render(extent, width_cm, layers, out.with_name(f"{out.stem}_{name}.png"))
