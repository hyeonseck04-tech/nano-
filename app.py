import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from matplotlib.lines import Line2D
import streamlit as st

st.set_page_config(
    page_title="나노돌기 시뮬레이션 & 3D 모델링",
    layout="wide",
)

plt.rcParams["axes.unicode_minus"] = False


def calc_membrane_state(
    z_norm: np.ndarray,
    H: float,
    R_top: float,
    R_bot: float,
    pitch: float,
    E_2d: float,
    eps_crit: float,
) -> dict:
    """무차원 침투 깊이 z_norm (0~1) 배열에 따른 막 변형률과 장력을 계산합니다."""
    r_cell = pitch / np.sqrt(np.pi)
    z_abs = z_norm * H

    r_tip = np.clip(R_top + (R_bot - R_top) * z_norm, 1e-6, None)
    effective_r = np.minimum(r_cell, r_tip + z_abs * 0.65)
    slant_length = np.sqrt(z_abs**2 + np.maximum(effective_r - r_tip, 0.0) ** 2)

    area_0 = np.pi * (r_cell**2)
    area_tip = np.pi * (r_tip**2)
    area_annulus_def = np.pi * np.maximum(effective_r**2 - r_tip**2, 0.0) + (
        2.0 * np.pi * ((r_tip + effective_r) * 0.5) * slant_length * 0.35
    )
    area_curr = np.maximum(area_0 - area_tip + area_annulus_def, area_0 * 1e-4)

    area_strain_pct = np.maximum((area_curr - area_0) / area_0 * 100.0, 0.0)
    tension_mNm = E_2d * (area_strain_pct / 100.0)

    crit_idx = np.where(area_strain_pct >= eps_crit)[0]
    if len(crit_idx) > 0:
        idx = int(crit_idx[0])
        ruptured = True
        rupture_z_norm = float(z_norm[idx])
        rupture_z_nm = float(z_abs[idx])
    else:
        ruptured = False
        rupture_z_norm = None
        rupture_z_nm = None

    return {
        "r_cell": r_cell,
        "z_abs": z_abs,
        "area_strain_pct": area_strain_pct,
        "tension_mNm": tension_mNm,
        "max_strain_pct": float(np.max(area_strain_pct)),
        "max_tension_mNm": float(np.max(tension_mNm)),
        "ruptured": ruptured,
        "rupture_z_norm": rupture_z_norm,
        "rupture_z_nm": rupture_z_nm,
    }


def make_graph_only(
    H: float,
    R_top: float,
    R_bot: float,
    pitch: float,
    E_2d: float,
    eps_crit: float,
    sim: dict,
):
    """[1. 시뮬레이션 그래프] 막 장력 곡선 & 피치-높이 파열 상도표만 생성합니다."""
    tension_crit = E_2d * (eps_crit / 100.0)
    z_norm = np.linspace(0.0, 1.0, 400)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), dpi=130)

    ax1.plot(z_norm, sim["tension_mNm"], color="#1f77b4", lw=2.2, label="Membrane Tension")
    ax1.axhline(
        tension_crit,
        color="#d62728",
        ls="--",
        lw=1.5,
        label=f"Critical Tension ({tension_crit:.1f} mN/m)",
    )
    if sim["ruptured"]:
        ax1.axvline(
            sim["rupture_z_norm"],
            color="#ff7f0e",
            ls=":",
            lw=1.8,
            label=f"Rupture z/H = {sim['rupture_z_norm']:.2f} ({sim['rupture_z_nm']:.1f} nm)",
        )
        ax1.scatter([sim["rupture_z_norm"]], [tension_crit], color="#d62728", zorder=5, s=45)

    ax1.set_title("Membrane Tension vs. Penetration (z/H)")
    ax1.set_xlabel("Normalized Penetration Depth (z / H)")
    ax1.set_ylabel("Membrane Tension (mN/m)")
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.0, max(float(np.max(sim["tension_mNm"])) * 1.15, tension_crit * 1.3, 10.0))
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper left", fontsize=8.5)

    pitch_grid = np.linspace(80.0, 320.0, 40)
    h_grid = np.linspace(60.0, 400.0, 40)
    P_mesh, H_mesh = np.meshgrid(pitch_grid, h_grid)
    rupture_map = np.zeros_like(P_mesh, dtype=float)

    for i in range(H_mesh.shape[0]):
        for j in range(P_mesh.shape[1]):
            res_ij = calc_membrane_state(
                z_norm=z_norm,
                H=float(H_mesh[i, j]),
                R_top=R_top,
                R_bot=R_bot,
                pitch=float(P_mesh[i, j]),
                E_2d=E_2d,
                eps_crit=eps_crit,
            )
            rupture_map[i, j] = (1.0 - res_ij["rupture_z_norm"]) if res_ij["ruptured"] else 0.0

    im = ax2.pcolormesh(
        pitch_grid,
        h_grid,
        rupture_map,
        shading="auto",
        cmap="YlOrRd",
        vmin=0.0,
        vmax=1.0,
    )
    ax2.scatter(
        [pitch],
        [H],
        color="#00b4d8",
        edgecolor="black",
        s=90,
        zorder=6,
        label="Current (Pitch, H)",
    )
    ax2.set_title("Rupture Map: Pitch vs. Pillar Height")
    ax2.set_xlabel("Center-to-Center Pitch (nm)")
    ax2.set_ylabel("Pillar Height H (nm)")
    ax2.legend(loc="lower right", fontsize=8.5)
    cbar = fig.colorbar(im, ax=ax2)
    cbar.set_label("Rupture Severity (0 = Intact, 1 = Early Rupture)")

    fig.tight_layout()
    return fig


def make_3d_nanostructure(
    H: float,
    R_top: float,
    R_bot: float,
    pitch: float,
    sim: dict,
    elev: float = 24.0,
    azim: float = -55.0,
):
    """[2. 나노 구조 3D 모델링] 원뿔대 나노돌기 어레이와 변형 막/파열 지점을 렌더링합니다."""
    fig = plt.figure(figsize=(10.5, 6.4), dpi=130)
    ax_3d = fig.add_subplot(111, projection="3d")

    span = pitch * 1.85

    gx = np.linspace(-span, span, 2)
    gy = np.linspace(-span, span, 2)
    Gx, Gy = np.meshgrid(gx, gy)
    ax_3d.plot_surface(Gx, Gy, np.zeros_like(Gx), color="#8d99ae", alpha=0.35, edgecolor="none")

    offsets = [-pitch, 0.0, pitch]
    theta = np.linspace(0.0, 2.0 * np.pi, 32)
    z_vals = np.linspace(0.0, H, 16)
    Theta_p, Z_p = np.meshgrid(theta, z_vals)
    R_p = R_bot + (R_top - R_bot) * (Z_p / H)

    for ox in offsets:
        for oy in offsets:
            Xp = ox + R_p * np.cos(Theta_p)
            Yp = oy + R_p * np.sin(Theta_p)
            ax_3d.plot_surface(Xp, Yp, Z_p, color="#4ea8de", alpha=0.78, edgecolor="none")

    r_grid = np.linspace(0.0, pitch * 0.9, 36)
    ang_grid = np.linspace(0.0, 2.0 * np.pi, 48)
    Rg, Ag = np.meshgrid(r_grid, ang_grid)
    Xm = Rg * np.cos(Ag)
    Ym = Rg * np.sin(Ag)

    active_z = sim["rupture_z_nm"] if sim["ruptured"] else H * 0.45
    Zm = active_z * np.exp(-((Rg / max(R_bot * 1.4, 1.0)) ** 2))
    ax_3d.plot_surface(Xm, Ym, Zm, color="#ffd166", alpha=0.58, edgecolor="none")

    if sim["ruptured"]:
        r_rup = R_top + (R_bot - R_top) * sim["rupture_z_norm"]
        ax_3d.scatter(
            [r_rup],
            [0.0],
            [sim["rupture_z_nm"]],
            color="#ef233c",
            s=70,
            depthshade=False,
        )

    legend_items = [
        Line2D([0], [0], marker="s", color="w", label="Nanopillar Array", markerfacecolor="#4ea8de", markersize=8),
        Line2D([0], [0], marker="s", color="w", label="Deformed Membrane", markerfacecolor="#ffd166", markersize=8),
        Line2D([0], [0], marker="o", color="w", label="Rupture Site", markerfacecolor="#ef233c", markersize=8),
    ]
    ax_3d.legend(handles=legend_items, loc="upper left", fontsize=8.5)
    ax_3d.set_title("3D Nanostructure Array & Deformed Membrane")
    ax_3d.set_xlabel("X (nm)")
    ax_3d.set_ylabel("Y (nm)")
    ax_3d.set_zlabel("Z (nm)")
    ax_3d.set_xlim(-span, span)
    ax_3d.set_ylim(-span, span)
    ax_3d.set_zlim(0.0, H + 35.0)
    ax_3d.view_init(elev=elev, azim=azim)
    fig.tight_layout()
    return fig


def _draw_film_layer(ax, x_min, x_max, y_min, y_max, z_bot, z_top, color, edge_color="#2b2d42", alpha=0.3):
    """필름 한 개 층의 상·하·측면과 경계선을 반투명 3D 블록으로 그립니다."""
    xs = np.linspace(x_min, x_max, 2)
    ys = np.linspace(y_min, y_max, 2)
    zs = np.linspace(z_bot, z_top, 2)

    XX, YY = np.meshgrid(xs, ys)
    ax.plot_surface(
        XX,
        YY,
        np.full_like(XX, z_top),
        color=color,
        alpha=alpha,
        edgecolor=edge_color,
        linewidth=0.5,
    )
    ax.plot_surface(
        XX,
        YY,
        np.full_like(XX, z_bot),
        color=color,
        alpha=min(alpha + 0.05, 0.65),
        edgecolor=edge_color,
        linewidth=0.5,
    )

    SX, SZ = np.meshgrid(xs, zs)
    ax.plot_surface(SX, np.full_like(SX, y_min), SZ, color=color, alpha=alpha, edgecolor=edge_color, linewidth=0.35)
    ax.plot_surface(
