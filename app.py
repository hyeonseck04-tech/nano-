import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from matplotlib.lines import Line2D
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="나노돌기 시뮬레이션 & 3D 모델링",
    layout="wide",
)

plt.rcParams["axes.unicode_minus"] = False

FILM_MATERIALS = {
    "PET": {"n": 1.57, "color": "#72efdd"},
    "PS": {"n": 1.59, "color": "#90e0ef"},
    "PMMA": {"n": 1.49, "color": "#a8dadc"},
    "PC": {"n": 1.58, "color": "#bde0fe"},
    "COC": {"n": 1.53, "color": "#cdb4db"},
}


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
    """[1. 시뮬레이션 그래프] 막 장력 곡선 & 피치-높이 파열 상도표"""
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

    pitch_grid = np.linspace(80.0, 800.0, 50)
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
    """[2. 나노 구조 3D 모델링] 기존 원뿔대 나노돌기 어레이와 변형 막/파열 지점"""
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


def _add_plotly_box(fig: go.Figure, x_min, x_max, y_min, y_max, z_bot, z_top, color, opacity, name, showlegend=False):
    """3D 직육면체 필름 층을 Plotly Surface로 추가합니다."""
    xs = np.array([x_min, x_max])
    ys = np.array([y_min, y_max])
    zs = np.array([z_bot, z_top])

    for z_val in zs:
        XX, YY = np.meshgrid(xs, ys)
        fig.add_trace(
            go.Surface(
                x=XX,
                y=YY,
                z=np.full_like(XX, z_val),
                colorscale=[[0, color], [1, color]],
                showscale=False,
                opacity=opacity,
                name=name,
                showlegend=showlegend,
                hoverinfo="skip",
            )
        )
        showlegend = False

    for y_val in ys:
        SX, SZ = np.meshgrid(xs, zs)
        fig.add_trace(
            go.Surface(
                x=SX,
                y=np.full_like(SX, y_val),
                z=SZ,
                colorscale=[[0, color], [1, color]],
                showscale=False,
                opacity=opacity,
                name=name,
                showlegend=False,
                hoverinfo="skip",
            )
        )

    for x_val in xs:
        SY, SZ2 = np.meshgrid(ys, zs)
        fig.add_trace(
            go.Surface(
                x=np.full_like(SY, x_val),
                y=SY,
                z=SZ2,
                colorscale=[[0, color], [1, color]],
                showscale=False,
                opacity=opacity,
                name=name,
                showlegend=False,
                hoverinfo="skip",
            )
        )


def make_interactive_film_model(
    H: float,
    R_top: float,
    R_bot: float,
    pitch: float,
    t_layer1: float,
    t_layer2: float,
    t_layer3: float,
    mat1_name: str,
    mat1_color: str,
    mat2_name: str,
    mat2_color: str,
    mat3_name: str,
    mat3_color: str,
):
    """
    [3. 3층 필름 모델 - 마우스 3D 회전 가능]
    - 상단 필름(Layer 1) 윗면과 돌기 아랫면을 z = 0.0에서 빈틈없이 접합
    - 돌기는 z = 0.0 ~ H 영역에만 위치해 필름 내부를 통과하지 않음
    - 돌기와 1층 필름을 동일 색상 톤으로 통일하고 층별 성분을 범례에 표시
    """
    span = pitch * 1.85
    film_top_z = 0.0

    z_l1_top = film_top_z
    z_l1_bot = z_l1_top - t_layer1
    z_l2_top = z_l1_bot
    z_l2_bot = z_l2_top - t_layer2
    z_l3_top = z_l2_bot
    z_l3_bot = z_l3_top - t_layer3

    fig = go.Figure()

    _add_plotly_box(
        fig,
        -span,
        span,
        -span,
        span,
        z_l1_bot,
        z_l1_top,
        color=mat1_color,
        opacity=0.22,
        name=f"Layer 1 ({mat1_name})",
        showlegend=True,
    )
    _add_plotly_box(
        fig,
        -span,
        span,
        -span,
        span,
        z_l2_bot,
        z_l2_top,
        color=mat2_color,
        opacity=0.24,
        name=f"Layer 2 ({mat2_name})",
        showlegend=True,
    )
    _add_plotly_box(
        fig,
        -span,
        span,
        -span,
        span,
        z_l3_bot,
        z_l3_top,
        color=mat3_color,
        opacity=0.28,
        name=f"Layer 3 ({mat3_name})",
        showlegend=True,
    )

    z_vals = np.linspace(0.0, H, 20)
    R_p = R_bot + (R_top - R_bot) * (z_vals / H)
    offsets = [-pitch, 0.0, pitch]
    theta = np.linspace(0.0, 2.0 * np.pi, 28)
    Theta_p, Z_p = np.meshgrid(theta, z_vals)
    _, R_mesh = np.meshgrid(theta, R_p)

    first_pillar = True
    for ox in offsets:
        for oy in offsets:
            Xp = ox + R_mesh * np.cos(Theta_p)
            Yp = oy + R_mesh * np.sin(Theta_p)
            fig.add_trace(
                go.Surface(
                    x=Xp,
                    y=Yp,
                    z=Z_p,
                    colorscale=[[0, mat1_color], [1, mat1_color]],
                    showscale=False,
                    opacity=0.38,
                    name=f"Nanopillars ({mat1_name} tone)",
                    showlegend=first_pillar,
                    hoverinfo="skip",
                )
            )
            first_pillar = False

            fig.add_trace(
                go.Scatter3d(
                    x=ox + R_bot * np.cos(theta),
                    y=oy + R_bot * np.sin(theta),
                    z=np.zeros_like(theta),
                    mode="lines",
                    line=dict(color="#0f766e", width=2),
                    showlegend=False,
                    hoverinfo="skip",
                )
            )

    fig.update_layout(
        title=f"Interactive 3D View: {mat1_name} / {mat2_name} / {mat3_name} Film & Nanopillars",
        height=620,
        margin=dict(l=0, r=0, t=45, b=0),
        scene=dict(
            xaxis=dict(title="X (nm)", range=[-span, span]),
            yaxis=dict(title="Y (nm)", range=[-span, span]),
            zaxis=dict(title="Z (nm)", range=[min(z_l3_bot - 15.0, -120.0), H + 30.0]),
            aspectmode="data",
        ),
        legend=dict(x=0.01, y=0.98),
    )
    return fig


def simulate_pillar_variation(
    H_values: np.ndarray,
    R_top: float,
    R_bot: float,
    pitch: float,
    E_2d: float,
    eps_crit: float,
    theta_intrinsic_deg: float = 75.0,
    n_pillar: float = 1.57,
    n_medium: float = 1.00,
):
    """돌기 높이(H) 변화에 따른 살균력 지수, 접촉각, 가시광선 투과성을 계산합니다."""
    r_cell = pitch / np.sqrt(np.pi)
    area_cell = np.pi * (r_cell**2)

    area_top = np.pi * (R_top**2)
    area_bot = np.pi * (R_bot**2)
    f_top = np.clip(area_top / area_cell, 0.01, 0.95)
    f_bot = np.clip(area_bot / area_cell, 0.02, 0.95)

    slant = np.sqrt(H_values**2 + np.maximum(R_bot - R_top, 0.0) ** 2)
    lateral_area = np.pi * (R_top + R_bot) * slant
    r_wenzel = 1.0 + lateral_area / area_cell

    z_norm = np.linspace(0.0, 1.0, 200)
    bactericidal_idx = []
    for h_val, r_w in zip(H_values, r_wenzel):
        z_abs = z_norm * h_val
        r_tip_z = np.clip(R_top + (R_bot - R_top) * z_norm, 1e-6, None)
        eff_r = np.minimum(r_cell, r_tip_z + z_abs * 0.65)
        slant_z = np.sqrt(z_abs**2 + np.maximum(eff_r - r_tip_z, 0.0) ** 2)
        area_curr = np.maximum(
            area_cell
            - np.pi * (r_tip_z**2)
            + np.pi * np.maximum(eff_r**2 - r_tip_z**2, 0.0)
            + 2.0 * np.pi * ((r_tip_z + eff_r) * 0.5) * slant_z * 0.35,
            area_cell * 1e-4,
        )
        max_strain = float(np.max((area_curr - area_cell) / area_cell * 100.0))
        score = 100.0 * (1.0 - np.exp(-1.35 * (max_strain / max(eps_crit, 1e-6))))
        bactericidal_idx.append(np.clip(score, 0.0, 100.0))
    bactericidal_idx = np.array(bactericidal_idx)

    theta_0_rad = np.deg2rad(theta_intrinsic_deg)
    cos_wenzel = np.clip(r_wenzel * np.cos(theta_0_rad), -1.0, 1.0)
    cassie_weight = np.clip((H_values - 50.0) / 350.0, 0.0, 0.75)
    cos_cassie = f_top * np.cos(theta_0_rad) - (1.0 - f_top)
    cos_eff = (1.0 - cassie_weight) * cos_wenzel + cassie_weight * cos_cassie
    contact_angle_deg = np.rad2deg(np.arccos(np.clip(cos_eff, -1.0, 1.0)))

    r_fresnel = ((n_pillar - n_medium) / (n_pillar + n_medium)) ** 2
    base_transmittance = (1.0 - r_fresnel) * 100.0
    scatter_loss_pct = np.clip(0.032 * H_values * (0.4 + 0.6 * f_bot), 0.0, 35.0)
    visible_transmittance_pct = np.clip(base_transmittance - scatter_loss_pct, 40.0, 100.0)

    return bactericidal_idx, contact_angle_deg, visible_transmittance_pct


def plot_pillar_trends(
    R_top: float,
    R_bot: float,
    pitch: float,
    E_2d: float,
    eps_crit: float,
    current_H: float,
    n_pillar: float = 1.57,
):
    """돌기 높이 변화에 따른 살균력 지수, 접촉각, 가시광선 투과성 추이 그래프"""
    H_grid = np.linspace(50.0, 400.0, 80)
    bact, ca, trans = simulate_pillar_variation(
        H_grid,
        R_top=R_top,
        R_bot=R_bot,
        pitch=pitch,
        E_2d=E_2d,
        eps_crit=eps_crit,
        n_pillar=n_pillar,
    )

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=130)

    axes[0].plot(H_grid, bact, color="#d62728", lw=2.3)
    axes[0].axvline(current_H, color="#444444", ls="--", lw=1.1)
    axes[0].set_title("Bactericidal Index vs. Height")
    axes[0].set_xlabel("Pillar Height H (nm)")
    axes[0].set_ylabel("Bactericidal Index (0-100)")
    axes[0].set_ylim(0, 105)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(H_grid, ca, color="#1f77b4", lw=2.3)
    axes[1].axvline(current_H, color="#444444", ls="--", lw=1.1)
    axes[1].set_title("Apparent Contact Angle vs. Height")
    axes[1].set_xlabel("Pillar Height H (nm)")
    axes[1].set_ylabel("Contact Angle (deg)")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(H_grid, trans, color="#2ca02c", lw=2.3)
    axes[2].axvline(current_H, color="#444444", ls="--", lw=1.1)
    axes[2].set_title("Visible Transmittance vs. Height")
    axes[2].set_xlabel("Pillar Height H (nm)")
    axes[2].set_ylabel("Transmittance (%)")
    axes[2].set_ylim(50, 100)
    axes[2].grid(True, alpha=0.3)

    fig.suptitle(
        "Effect of Nanopillar Height (H) on Bactericidal, Wetting, and Optical Properties",
        fontsize=12,
        y=1.02,
    )
    fig.tight_layout()
    return fig


st.title("나노돌기 막 변형·파열 시뮬레이터 & 3D 모델링")
st.caption("1. 시뮬레이션 그래프, 2. 기존 나노 구조 3D 모델링, 3. 마우스 회전 3층 필름 모델, 4. 돌기 변화 특성 추이를 표시합니다.")

material_options = list(FILM_MATERIALS.keys()) + ["사용자 지정(Custom)"]

with st.sidebar:
    st.header("1. 나노돌기 기하 치수")
    H = st.slider("돌기 높이 H (nm)", min_value=50.0, max_value=450.0, value=200.0, step=5.0)
    d_top = st.slider("상단 직경 D_top (nm)", min_value=10.0, max_value=160.0, value=60.0, step=2.0)
    d_bot = st.slider("하단 직경 D_bot (nm)", min_value=20.0, max_value=220.0, value=100.0, step=2.0)
    pitch = st.slider("돌기 간격 Pitch (nm)", min_value=80.0, max_value=800.0, value=170.0, step=5.0)

    st.header("2. 막 물성 및 파열 기준")
    E_2d = st.slider("2D 탄성 계수 E_2D (mN/m)", min_value=50.0, max_value=500.0, value=200.0, step=10.0)
    eps_crit = st.slider("임계 면적 변형률 ε_crit (%)", min_value=0.5, max_value=20.0, value=4.0, step=0.5)

    st.header("3. 3층 필름 성분·두께 및 2번 3D 시점")
    mat1_choice = st.selectbox("1층(상단) 성분", material_options, index=0)
    if mat1_choice == "사용자 지정(Custom)":
        mat1_name = st.text_input("1층 성분명", value="Custom_L1")
        mat1_color = st.color_picker("1층·돌기 색상", value="#72efdd")
    else:
        mat1_name = mat1_choice
        mat1_color = FILM_MATERIALS[mat1_choice]["color"]

    mat2_choice = st.selectbox("2층(중간) 성분", material_options, index=1)
    if mat2_choice == "사용자 지정(Custom)":
        mat2_name = st.text_input("2층 성분명", value="Custom_L2")
        mat2_color = st.color_picker("2층 색상", value="#90e0ef")
    else:
        mat2_name = mat2_choice
        mat2_color = FILM_MATERIALS[mat2_choice]["color"]

    mat3_choice = st.selectbox("3층(하단) 성분", material_options, index=0)
    if mat3_choice == "사용자 지정(Custom)":
        mat3_name = st.text_input("3층 성분명", value="Custom_L3")
        mat3_color = st.color_picker("3층 색상", value="#adb5bd")
    else:
        mat3_name = mat3_choice
        mat3_color = FILM_MATERIALS[mat3_choice]["color"]

    t_layer1 = st.slider("1층(상단) 두께 t_layer1 (nm)", min_value=5.0, max_value=120.0, value=30.0, step=5.0)
    t_layer2 = st.slider("2층(중간) 두께 t_layer2 (nm)", min_value=5.0, max_value=120.0, value=30.0, step=5.0)
    t_layer3 = st.slider("3층(하단) 두께 t_layer3 (nm)", min_value=5.0, max_value=120.0, value=30.0, step=5.0)
    elev = st.slider("2번 모델 앙각 elev (deg)", min_value=5.0, max_value=75.0, value=24.0, step=1.0)
    azim = st.slider("2번 모델 방위각 azim (deg)", min_value=-180.0, max_value=180.0, value=-55.0, step=5.0)

R_top = d_top / 2.0
R_bot = d_bot / 2.0
z_norm = np.linspace(0.0, 1.0, 400)
sim = calc_membrane_state(z_norm, H, R_top, R_bot, pitch, E_2d, eps_crit)
tension_crit = E_2d * (eps_crit / 100.0)
n_pillar_active = FILM_MATERIALS.get(mat1_name, {}).get("n", 1.57)

col1, col2, col3, col4 = st.columns(4)
col1.metric("단위 셀 등가 반경", f"{sim['r_cell']:.2f} nm")
col2.metric("최대 면적 변형률", f"{sim['max_strain_pct']:.2f} %", delta=f"임계 {eps_crit:.1f}%")
col3.metric(
    "최대 막 장력",
    f"{sim['max_tension_mNm']:.2f} mN/m",
    delta=f"임계 {tension_crit:.1f} mN/m",
)
if sim["ruptured"]:
    pct_of_h = (sim["rupture_z_nm"] / H) * 100.0
    col4.metric(
        "파열 판정",
        "RUPTURE (파열)",
        delta=f"{sim['rupture_z_nm']:.1f} nm ({pct_of_h:.1f}%)",
        delta_color="inverse",
    )
else:
    col4.metric("파열 판정", "INTACT (미파열)", delta="임계 미도달", delta_color="normal")

st.divider()
st.subheader("1. 시뮬레이션 그래프")
fig_graph = make_graph_only(H, R_top, R_bot, pitch, E_2d, eps_crit, sim)
st.pyplot(fig_graph, use_container_width=True)

st.divider()
st.subheader("2. 나노 구조 3D 모델링")
fig_3d = make_3d_nanostructure(H, R_top, R_bot, pitch, sim, elev=elev, azim=azim)
st.pyplot(fig_3d, use_container_width=True)

st.divider()
st.subheader(f"3. 3층 필름 모델 ({mat1_name} / {mat2_name} / {mat3_name})")
fig_film = make_interactive_film_model(
    H=H,
    R_top=R_top,
    R_bot=R_bot,
    pitch=pitch,
    t_layer1=t_layer1,
    t_layer2=t_layer2,
    t_layer3=t_layer3,
    mat1_name=mat1_name,
    mat1_color=mat1_color,
    mat2_name=mat2_name,
    mat2_color=mat2_color,
    mat3_name=mat3_name,
    mat3_color=mat3_color,
)
st.plotly_chart(fig_film, use_container_width=True)

st.divider()
st.subheader("4. 돌기 변화에 따른 살균력·접촉각·가시광선 투과성 추이")
fig_trends = plot_pillar_trends(
    R_top=R_top,
    R_bot=R_bot,
    pitch=pitch,
    E_2d=E_2d,
    eps_crit=eps_crit,
    current_H=H,
    n_pillar=n_pillar_active,
)
st.pyplot(fig_trends, use_container_width=True)
