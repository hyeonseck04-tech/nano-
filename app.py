import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

try:
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except ModuleNotFoundError:
    go = None
    HAS_PLOTLY = False

st.set_page_config(
    page_title="3층 항균 나노필름 역학·광학 통합 시뮬레이터",
    layout="wide",
)

# ==========================================
# 0. 기본 물리 상수 및 표준 재료/균종 데이터
# ==========================================
N_AIR = 1.00
LAMBDA_VIS_NM = 550.0
K_B_T_J = 4.11e-21
R_CELL_NM = 500.0

BACTERIA_DB = {
    "그람음성균 (E. coli 기준)": {
        "K_A": 0.12,
        "eps_crit": 0.045,
        "P_turgor": 0.15,
        "W_adh": 1.8,
        "kappa_kBT": 20.0,
    },
    "그람양성균 (S. aureus 기준)": {
        "K_A": 0.35,
        "eps_crit": 0.085,
        "P_turgor": 0.80,
        "W_adh": 2.2,
        "kappa_kBT": 65.0,
    },
}

MATERIAL_RI_DB = {
    "PET (n = 1.57)": 1.57,
    "PS (n = 1.59)": 1.59,
    "PMMA (n = 1.49)": 1.49,
    "PC (n = 1.58)": 1.58,
}

st.title("3층(PET-PS-PET) 나노필러 항균 필름: 역학 파열 및 광학 시뮬레이터")
st.caption("나노 돌기 단독 3D 모델, 슬림화된 3층 필름 적층 3D 구조, 핵심 성능 지표 시뮬레이터입니다.")

# ==========================================
# 1. 사이드바: 설계 변수 및 재료 선택
# ==========================================
with st.sidebar:
    st.header("1. 나노 돌기 기하 구조 (설계 변수)")
    pillar_h = st.slider("돌기 높이 H (nm)", min_value=50, max_value=600, value=600, step=10)
    pillar_p = st.slider("돌기 중심 간격 Pitch (nm)", min_value=80, max_value=700, value=500, step=10)
    pillar_r_tip = st.slider("돌기 상단 반경 R_tip (nm)", min_value=10, max_value=300, value=105, step=5)
    pillar_r_base = st.slider("돌기 하단 반경 R_base (nm)", min_value=20, max_value=400, value=190, step=5)

    st.divider()
    st.header("2. 대상 세균 선택")
    bact_preset = st.selectbox("대상 균종", list(BACTERIA_DB.keys()))
    bact_props = BACTERIA_DB[bact_preset]
    st.info(
        f"**적용된 고유 물성 ({bact_preset})**\n"
        f"- 면 팽창 탄성계수 $K_A$: `{bact_props['K_A']} N/m`\n"
        f"- 임계 면적 변형률 $\\varepsilon_{{crit}}$: `{bact_props['eps_crit']*100:.1f} %`\n"
        f"- 내부 팽압 $P_{{turgor}}$: `{bact_props['P_turgor']} MPa`\n"
        f"- 접착 에너지 $W_{{adh}}$: `{bact_props['W_adh']} mJ/m²`\n"
        f"- 굽힘 강성 $\\kappa$: `{bact_props['kappa_kBT']} k_B T`"
    )

    st.divider()
    st.header("3. 필름 층 두께 및 소재 선택")
    mat_top = st.selectbox("상단 돌기·기재층 소재", list(MATERIAL_RI_DB.keys()), index=0)
    mat_mid = st.selectbox("중간 완충·접착층 소재", list(MATERIAL_RI_DB.keys()), index=1)
    mat_bot = st.selectbox("하단 기재층 소재", list(MATERIAL_RI_DB.keys()), index=0)

    n_top = MATERIAL_RI_DB[mat_top]
    n_mid = MATERIAL_RI_DB[mat_mid]
    n_bot = MATERIAL_RI_DB[mat_bot]

    t_top = st.slider("상단층 두께 (nm)", 100, 2000, 1000, 500)
    t_mid = st.slider("중간층 두께 (nm)", 100, 50000, 30000, 500)
    t_bot = st.slider("하단층 두께 (nm)", 100, 70000, 60000, 500)
    max_haze_limit = st.slider("허용 최대 광학 헤이즈 상한 (%)", 0.5, 5.0, 2.0, 0.1)

    st.divider()
    st.header("4. 3D 시각화 비율 옵션")
    film_vis_scale = st.slider(
        "3층 필름 시각화 두께 배율",
        min_value=0.05,
        max_value=0.60,
        value=0.18,
        step=0.01,
        help="3D 적층 모델에서 필름 층을 얇고 슬림하게 표시하기 위한 시각적 스케일 배율입니다.",
    )

# ==========================================
# 2. 물리·광학 계산 함수
# ==========================================
def evaluate_film_performance(H, P, R_tip, R_base, props, n1, n2, n3, haze_lim):
    K_A = props["K_A"]
    eps_c = props["eps_crit"]
    P_tur_pa = props["P_turgor"] * 1e6
    W_adh_jm2 = props["W_adh"] * 1e-3
    kappa_j = props["kappa_kBT"] * K_B_T_J

    h_m = H * 1e-9
    p_m = P * 1e-9
    r_tip_m = R_tip * 1e-9
    r_base_m = R_base * 1e-9
    r_cell_m = R_CELL_NM * 1e-9

    t_pre = 0.5 * P_tur_pa * r_cell_m
    eps_pre = t_pre / K_A

    gap_m = max(p_m - 2.0 * r_base_m, 1e-9)
    half_gap_m = 0.5 * gap_m

    bending_energy_density = kappa_j / (2.0 * (r_tip_m ** 2))
    net_driving_energy = max(W_adh_jm2 - bending_energy_density, 0.0)
    eps_sag_drive = np.sqrt(2.0 * net_driving_energy / K_A)

    d_unbounded = half_gap_m * np.sqrt((1.0 + eps_sag_drive) ** 2 - 1.0)
    sag_m = min(h_m, d_unbounded)

    eps_geom = (np.sqrt(half_gap_m ** 2 + sag_m ** 2) - half_gap_m) / half_gap_m
    curvature_ratio = np.sqrt(half_gap_m / r_tip_m)
    eps_max = eps_pre + eps_geom * curvature_ratio

    rupture_ratio = eps_max / eps_c
    is_ruptured = rupture_ratio >= 1.0

    fill_factor = min(
        (np.pi * (R_base ** 2 + R_base * R_tip + R_tip ** 2)) / (3.0 * (P ** 2)),
        1.0,
    )
    n_eff_pillar = np.sqrt(fill_factor * (n1 ** 2) + (1.0 - fill_factor) * (N_AIR ** 2))

    def fresnel_r(na, nb):
        return ((na - nb) / (na + nb)) ** 2

    r_total = (
        fresnel_r(N_AIR, n_eff_pillar)
        + fresnel_r(n_eff_pillar, n1)
        + fresnel_r(n1, n2)
        + fresnel_r(n2, n3)
    )
    transmittance_pct = (1.0 - r_total) * 100.0

    delta_phi = (2.0 * np.pi / LAMBDA_VIS_NM) * (n1 - N_AIR) * H
    haze_pct = 100.0 * fill_factor * (1.0 - fill_factor) * (delta_phi ** 2) * ((P / LAMBDA_VIS_NM) ** 2)
    is_transparent = haze_pct <= haze_lim

    return {
        "eps_max": eps_max,
        "rupture_ratio": rupture_ratio,
        "is_ruptured": is_ruptured,
        "n_eff_pillar": n_eff_pillar,
        "transmittance_pct": transmittance_pct,
        "haze_pct": haze_pct,
        "is_transparent": is_transparent,
    }


res = evaluate_film_performance(
    pillar_h,
    pillar_p,
    pillar_r_tip,
    pillar_r_base,
    bact_props,
    n_top,
    n_mid,
    n_bot,
    max_haze_limit,
)

# ==========================================
# 3. 상단 핵심 요약 KPI
# ==========================================
col1, col2, col3, col4 = st.columns(4)
with col1:
    status_bact = "파열 달성 (항균 OK)" if res["is_ruptured"] else "미파열 (치수 보완 필요)"
    st.metric(
        label="최대 국소 변형률 ε_max",
        value=f"{res['eps_max']*100:.2f} %",
        delta=f"임계비 {res['rupture_ratio']:.2f}x ({status_bact})",
        delta_color="normal" if res["is_ruptured"] else "inverse",
    )
with col2:
    status_opt = "투명도 OK" if res["is_transparent"] else "헤이즈 초과 (NG)"
    st.metric(
        label="예측 광학 헤이즈 (Haze)",
        value=f"{res['haze_pct']:.2f} %",
        delta=f"상한 {max_haze_limit:.1f}% ({status_opt})",
        delta_color="normal" if res["is_transparent"] else "inverse",
    )
with col3:
    st.metric(
        label="유효 돌기층 굴절률 (n_eff)",
        value=f"{res['n_eff_pillar']:.3f}",
        delta=f"상단 {n_top:.2f} → 공기 {N_AIR:.2f} 완충",
    )
with col4:
    st.metric(
        label="계면 투과율 (프레넬 반사 반영)",
        value=f"{res['transmittance_pct']:.2f} %",
        delta=f"층간 Δn = {abs(n_top - n_mid):.2f}",
    )

st.divider()

# ==========================================
# 4. 3D 모델링 (돌기 단독 3D + 슬림 3층 필름 3D)
# ==========================================
n_grid = 3
span = pillar_p * n_grid
half = span / 2.0

theta = np.linspace(0, 2 * np.pi, 28)
z_levels = np.linspace(0.0, pillar_h, 14)
Theta, Z_grid = np.meshgrid(theta, z_levels)
R_grid = pillar_r_base + (pillar_r_tip - pillar_r_base) * (Z_grid / pillar_h)
offsets = [(ix - (n_grid - 1) / 2.0) * pillar_p for ix in range(n_grid)]

# 4-1. 나노 돌기 단독 3D 모델
st.subheader("4-1. 나노 돌기 단독 3D 모델")
st.caption(f"기재층을 제외한 상단 나노 돌기 배열 단독 형상 (H={pillar_h} nm, Pitch={pillar_p} nm, R_base={pillar_r_base} nm → R_tip={pillar_r_tip} nm)")

if HAS_PLOTLY:
    fig_pillar_only = go.Figure()
    first_p = True
    for ox in offsets:
        for oy in offsets:
            X_p = ox + R_grid * np.cos(Theta)
            Y_p = oy + R_grid * np.sin(Theta)
            fig_pillar_only.add_trace(
                go.Surface(
                    x=X_p,
                    y=Y_p,
                    z=Z_grid,
                    colorscale=[[0, "#1D4ED8"], [1, "#60A5FA"]],
                    showscale=False,
                    opacity=0.96,
                    name=f"나노 돌기 ({mat_top})",
                    showlegend=first_p,
                )
            )
            first_p = False

    fig_pillar_only.update_layout(
        scene=dict(
            xaxis_title="X (nm)",
            yaxis_title="Y (nm)",
            zaxis_title="높이 Z (nm)",
            aspectmode="data",
        ),
        height=460,
        margin=dict(l=0, r=0, t=20, b=0),
    )
    st.plotly_chart(fig_pillar_only, use_container_width=True)
else:
    fig_p_mpl = plt.figure(figsize=(8.0, 4.8))
    ax_p = fig_p_mpl.add_subplot(111, projection="3d")
    for ox in offsets:
        for oy in offsets:
            X_p = ox + R_grid * np.cos(Theta)
            Y_p = oy + R_grid * np.sin(Theta)
            ax_p.plot_surface(
                X_p,
                Y_p,
                Z_grid,
                color="#2563EB",
                alpha=0.92,
                edgecolor="#1E3A8A",
                linewidth=0.3,
            )
    ax_p.set_xlim(-half, half)
    ax_p.set_ylim(-half, half)
    ax_p.set_zlim(0.0, max(pillar_h, 100.0))
    ax_p.set_xlabel("X (nm)")
    ax_p.set_ylabel("Y (nm)")
    ax_p.set_zlabel("높이 Z (nm)")
    ax_p.view_init(elev=24, azim=-55)
    fig_p_mpl.tight_layout()
    st.pyplot(fig_p_mpl)
    plt.close(fig_p_mpl)

st.divider()

# 4-2. 3층 필름(얇게 시각화) + 상단 나노 돌기 3D 구조
st.subheader("4-2. 3층 필름(슬림 시각화) 및 상단 나노 돌기 3D 구조")
t_top_vis = t_top * film_vis_scale
t_mid_vis = t_mid * film_vis_scale
t_bot_vis = t_bot * film_vis_scale

z_top_surface = 0.0
z_top_bot = -t_top_vis
z_mid_bot = z_top_bot - t_mid_vis
z_bot_bot = z_mid_bot - t_bot_vis

st.caption(
    f"시각화 두께 배율 {film_vis_scale:.2f}x 적용 → 표시 두께: 상단 {t_top_vis:.1f} nm / 중간 {t_mid_vis:.1f} nm / 하단 {t_bot_vis:.1f} nm "
    f"(실제 설정: {t_top} / {t_mid} / {t_bot} nm)"
)

if HAS_PLOTLY:
    fig_3d = go.Figure()

    def add_box_layer(fig, x_range, y_range, z0, z1, color, opacity, name):
        x0, x1 = x_range
        y0, y1 = y_range
        vx = [x0, x1, x1, x0, x0, x1, x1, x0]
        vy = [y0, y0, y1, y1, y0, y0, y1, y1]
        vz = [z0, z0, z0, z0, z1, z1, z1, z1]
        i = [7, 0, 0, 0, 4, 4, 6, 6, 4, 0, 3, 2]
        j = [3, 4, 1, 2, 5, 6, 5, 2, 0, 1, 6, 3]
        k = [0, 7, 2, 3, 6, 7, 1, 1, 5, 5, 7, 6]
        fig.add_trace(
            go.Mesh3d(
                x=vx,
                y=vy,
                z=vz,
                i=i,
                j=j,
                k=k,
                color=color,
                opacity=opacity,
                name=name,
                showlegend=True,
            )
        )

    add_box_layer(fig_3d, (-half, half), (-half, half), z_bot_bot, z_mid_bot, "#4A777A", 0.88, f"하단층 ({mat_bot})")
    add_box_layer(fig_3d, (-half, half), (-half, half), z_mid_bot, z_top_bot, "#E6A15C", 0.85, f"중간층 ({mat_mid})")
    add_box_layer(fig_3d, (-half, half), (-half, half), z_top_bot, z_top_surface, "#3B82F6", 0.45, f"상단층 ({mat_top})")

    first_pillar = True
    for ox in offsets:
        for oy in offsets:
            X_p = ox + R_grid * np.cos(Theta)
            Y_p = oy + R_grid * np.sin(Theta)
            fig_3d.add_trace(
                go.Surface(
                    x=X_p,
                    y=Y_p,
                    z=Z_grid,
                    colorscale=[[0, "#2563EB"], [1, "#60A5FA"]],
                    showscale=False,
                    opacity=0.94,
                    name=f"나노 돌기 ({mat_top})",
                    showlegend=first_pillar,
                )
            )
            first_pillar = False

    fig_3d.update_layout(
        scene=dict(
            xaxis_title="X (nm)",
            yaxis_title="Y (nm)",
            zaxis_title="Z (nm)",
            aspectmode="manual",
            aspectratio=dict(x=1.0, y=1.0, z=0.55),
        ),
        height=560,
        margin=dict(l=0, r=0, t=20, b=0),
    )
    st.plotly_chart(fig_3d, use_container_width=True)
else:
    fig_mpl = plt.figure(figsize=(8.4, 5.6))
    ax = fig_mpl.add_subplot(111, projection="3d")

    def plot_mpl_box(z0, z1, color, alpha):
        xs = np.array([[-half, half], [-half, half]])
        ys = np.array([[-half, -half], [half, half]])
        ax.plot_surface(xs, ys, np.full_like(xs, z0), color=color, alpha=alpha, edgecolor="#1E293B", linewidth=0.5)
        ax.plot_surface(xs, ys, np.full_like(xs, z1), color=color, alpha=alpha, edgecolor="#1E293B", linewidth=0.5)

    plot_mpl_box(z_bot_bot, z_mid_bot, "#4A777A", 0.80)
    plot_mpl_box(z_mid_bot, z_top_bot, "#E6A15C", 0.75)
    plot_mpl_box(z_top_bot, z_top_surface, "#3B82F6", 0.50)

    for ox in offsets:
        for oy in offsets:
            X_p = ox + R_grid * np.cos(Theta)
            Y_p = oy + R_grid * np.sin(Theta)
            ax.plot_surface(X_p, Y_p, Z_grid, color="#2563EB", alpha=0.92, edgecolor="#1E3A8A", linewidth=0.3)

    ax.set_xlim(-half, half)
    ax.set_ylim(-half, half)
    ax.set_zlim(z_bot_bot, max(pillar_h, 100.0))
    ax.set_box_aspect((1.0, 1.0, 0.55))
    ax.set_xlabel("X (nm)")
    ax.set_ylabel("Y (nm)")
    ax.set_zlabel("Z (nm)")
    ax.view_init(elev=22, azim=-55)
    fig_mpl.tight_layout()
    st.pyplot(fig_mpl)
    plt.close(fig_mpl)
