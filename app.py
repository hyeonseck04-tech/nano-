import numpy as np
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="3층 항균 나노필름 역학·광학 통합 시뮬레이터",
    layout="wide",
)

# ==========================================
# 0. 기본 물리 상수 및 표준 재료/균종 데이터 (임의 보정 상수 제거)
# ==========================================
N_AIR = 1.00                    # 공기 굴절률 (-)
LAMBDA_VIS_NM = 550.0           # 가시광선 중심 파장 (nm)
K_B_T_J = 4.11e-21              # 상온(298 K) 열에너지 k_B * T (J)
R_CELL_NM = 500.0               # 대표 세균 반경 (nm)

# 균종별 문헌 기반 고유 물성
# K_A: 면 팽창 탄성계수 (N/m), eps_crit: 임계 면적 변형률 (-),
# P_turgor: 내부 팽압 (MPa), W_adh: 표면 접착 에너지 (mJ/m^2), kappa_kBT: 굽힘 강성 (k_B*T)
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

# 고분자 소재별 고유 굴절률 (n at 550 nm)
MATERIAL_RI_DB = {
    "PET (n = 1.57)": 1.57,
    "PS (n = 1.59)": 1.59,
    "PMMA (n = 1.49)": 1.49,
    "PC (n = 1.58)": 1.58,
}

st.title("3층(PET-PS-PET) 나노필러 항균 필름: 역학 파열 및 광학 시뮬레이터")
st.caption("임의 보정 계수 없이 기하학·탄성역학·광학 기본 원리만으로 나노 돌기 치수별 세균 파열과 투명도를 계산합니다.")

# ==========================================
# 1. 사이드바: 설계 변수 및 재료 선택
# ==========================================
with st.sidebar:
    st.header("1. 나노 돌기 기하 구조 (설계 변수)")
    pillar_h = st.slider("돌기 높이 H (nm)", min_value=50, max_value=600, value=300, step=10)
    pillar_p = st.slider("돌기 중심 간격 Pitch (nm)", min_value=80, max_value=600, value=220, step=10)
    pillar_r_tip = st.slider("돌기 상단 반경 R_tip (nm)", min_value=10, max_value=100, value=25, step=5)
    pillar_r_base = st.slider("돌기 하단 반경 R_base (nm)", min_value=20, max_value=150, value=55, step=5)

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

    t_top = st.slider("상단층 두께 (nm)", 100, 1000, 300, 50)
    t_mid = st.slider("중간층 두께 (nm)", 100, 1000, 250, 50)
    t_bot = st.slider("하단층 두께 (nm)", 100, 1000, 350, 50)

    max_haze_limit = st.slider("허용 최대 광학 헤이즈 상한 (%)", 0.5, 5.0, 2.0, 0.1)


# ==========================================
# 2. 순수 물리·광학 원리 기반 계산 함수
# ==========================================
def evaluate_film_performance(H, P, R_tip, R_base, props, n1, n2, n3, haze_lim):
    K_A = props["K_A"]                      # N/m
    eps_c = props["eps_crit"]               # -
    P_tur_pa = props["P_turgor"] * 1e6      # Pa
    W_adh_jm2 = props["W_adh"] * 1e-3       # J/m^2
    kappa_j = props["kappa_kBT"] * K_B_T_J  # J

    # 단위 변환 (nm -> m)
    h_m = H * 1e-9
    p_m = P * 1e-9
    r_tip_m = R_tip * 1e-9
    r_base_m = R_base * 1e-9
    r_cell_m = R_CELL_NM * 1e-9

    # ------------------------------------------
    # A. 역학 파열 모델 (임의 피팅 계수 없음)
    # ------------------------------------------
    # 1) 라플라스 법칙에 의한 팽압 예인장(pre-tension) 및 초기 변형률
    #    구형 셀 막 장력 T_pre = P_turgor * R_cell / 2
    t_pre = 0.5 * P_tur_pa * r_cell_m
    eps_pre = t_pre / K_A

    # 2) 돌기 사이 유효 간격 (gap)
    gap_m = max(p_m - 2.0 * r_base_m, 1e-9)
    half_gap_m = 0.5 * gap_m

    # 3) 에너지 균형(접착 일 W_adh vs. 신장 탄성에너지 + 굽힘 에너지)으로 유도한 처짐 깊이(sag_depth)
    #    선형 탄성 근사: W_adh ~ 0.5 * K_A * eps_sag^2 + kappa / (2 * R_tip^2)
    bending_energy_density = kappa_j / (2.0 * (r_tip_m ** 2))
    net_driving_energy = max(W_adh_jm2 - bending_energy_density, 0.0)
    eps_sag_drive = np.sqrt(2.0 * net_driving_energy / K_A)

    #    기하학적 처짐 깊이 d: sqrt(half_gap^2 + d^2) / half_gap = 1 + eps_sag_drive
    d_unbounded = half_gap_m * np.sqrt((1.0 + eps_sag_drive) ** 2 - 1.0)
    #    바닥(z=0)에 닿으면 처짐은 돌기 높이 H로 물리적 제한됨
    sag_m = min(h_m, d_unbounded)

    # 4) 실제 기하학적 면적(길이) 증가율 및 돌기 끝단 곡률 응력 집중
    #    끝단 반경(r_tip) 대비 반간격(half_gap) 비율에 의한 국소 집중
    eps_geom = (np.sqrt(half_gap_m ** 2 + sag_m ** 2) - half_gap_m) / half_gap_m
    curvature_ratio = np.sqrt(half_gap_m / r_tip_m)
    eps_max = eps_pre + eps_geom * curvature_ratio

    rupture_ratio = eps_max / eps_c
    is_ruptured = rupture_ratio >= 1.0

    # ------------------------------------------
    # B. 광학 모델 (유효 매질 근사 & 프레넬 반사 & 파장비 산란)
    # ------------------------------------------
    # 1) 원뿔대 돌기 배열의 체적 충전율(Volume Fill Factor)
    #    V_frustum = (1/3)*pi*H*(R_base^2 + R_base*R_tip + R_tip^2), V_cell = P^2 * H
    fill_factor = min(
        (np.pi * (R_base ** 2 + R_base * R_tip + R_tip ** 2)) / (3.0 * (P ** 2)),
        1.0,
    )

    # 2) Maxwell-Garnett / Bruggeman 선형 유전율 혼합 유효 매질 근사 (EMA)
    n_eff_pillar = np.sqrt(fill_factor * (n1 ** 2) + (1.0 - fill_factor) * (N_AIR ** 2))

    # 3) 수직 입사 프레넬 계면 반사율 합산
    def fresnel_r(na, nb):
        return ((na - nb) / (na + nb)) ** 2

    r_total = (
        fresnel_r(N_AIR, n_eff_pillar)
        + fresnel_r(n_eff_pillar, n1)
        + fresnel_r(n1, n2)
        + fresnel_r(n2, n3)
    )
    transmittance_pct = (1.0 - r_total) * 100.0

    # 4) 서브파장 위상 지연(Optical Path Difference) 기반 산란 헤이즈(Haze)
    #    위상차 delta_phi = (2*pi / lambda) * (n1 - n_air) * H
    #    미세 산란 근사: Haze (%) ~ 100 * fill_factor * (1 - fill_factor) * (delta_phi)^2 * (P / lambda)^2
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
    pillar_h, pillar_p, pillar_r_tip, pillar_r_base,
    bact_props, n_top, n_mid, n_bot, max_haze_limit,
)

# ==========================================
# 3. 상단 핵심 요약 KPI 표시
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
# 4. 탭 구성: 3D 필름 구조 뷰 & 통합 디자인 맵
# ==========================================
tab_3d, tab_map = st.tabs(["3층 필름 + 나노 돌기 3D 구조", "항균 파열 × 투명도 동시 만족 디자인 맵"])

with tab_3d:
    st.subheader("3층 적층 및 상단 나노 돌기 3D 시각화")
    fig_3d = go.Figure()

    n_grid = 3
    span = pillar_p * n_grid
    half = span / 2.0

    # 상단층 윗면을 z = 0으로 설정하여 돌기가 표면 위에 정확히 밀착 배치
    z_top_surface = 0.0
    z_top_bot = -t_top
    z_mid_bot = z_top_bot - t_mid
    z_bot_bot = z_mid_bot - t_bot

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
                x=vx, y=vy, z=vz, i=i, j=j, k=k,
                color=color, opacity=opacity, name=name, showlegend=True,
            )
        )

    add_box_layer(fig_3d, (-half, half), (-half, half), z_bot_bot, z_mid_bot, "#4A777A", 0.85, f"하단층 ({mat_bot})")
    add_box_layer(fig_3d, (-half, half), (-half, half), z_mid_bot, z_top_bot, "#E6A15C", 0.80, f"중간층 ({mat_mid})")
    add_box_layer(fig_3d, (-half, half), (-half, half), z_top_bot, z_top_surface, "#3B82F6", 0.35, f"상단층 ({mat_top})")

    theta = np.linspace(0, 2 * np.pi, 24)
    z_levels = np.linspace(0.0, pillar_h, 12)
    Theta, Z_grid = np.meshgrid(theta, z_levels)
    R_grid = pillar_r_base + (pillar_r_tip - pillar_r_base) * (Z_grid / pillar_h)

    offsets = [(ix - (n_grid - 1) / 2.0) * pillar_p for ix in range(n_grid)]
    first_pillar = True
    for ox in offsets:
        for oy in offsets:
            X_p = ox + R_grid * np.cos(Theta)
            Y_p = oy + R_grid * np.sin(Theta)
            fig_3d.add_trace(
                go.Surface(
                    x=X_p, y=Y_p, z=Z_grid,
                    colorscale=[[0, "#2563EB"], [1, "#60A5FA"]],
                    showscale=False,
                    opacity=0.92,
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
            aspectmode="data",
        ),
        height=600,
        margin=dict(l=0, r=0, t=20, b=0),
    )
    st.plotly_chart(fig_3d, use_container_width=True)

with tab_map:
    st.subheader("돌기 높이(H) × 간격(Pitch) 조합별 유효 설계 영역 탐색")
    st.write("선택한 균종과 필름 소재 조건에서 **세균 파열(ε_max ≥ ε_crit)**과 **광학 투명도(Haze ≤ 상한)**를 동시에 만족하는 구간을 표시합니다.")

    h_arr = np.linspace(50, 600, 55)
    p_arr = np.linspace(80, 600, 55)
    P_mesh, H_mesh = np.meshgrid(p_arr, h_arr)

    Zone_grid = np.zeros_like(H_mesh)
    for i in range(H_mesh.shape[0]):
        for j in range(H_mesh.shape[1]):
            out = evaluate_film_performance(
                H_mesh[i, j], P_mesh[i, j], pillar_r_tip, pillar_r_base,
                bact_props, n_top, n_mid, n_bot, max_haze_limit,
            )
            if out["is_ruptured"] and out["is_transparent"]:
                Zone_grid[i, j] = 3
            elif out["is_ruptured"] and not out["is_transparent"]:
                Zone_grid[i, j] = 2
            elif not out["is_ruptured"] and out["is_transparent"]:
                Zone_grid[i, j] = 1
            else:
                Zone_grid[i, j] = 0

    fig_map = go.Figure()
    fig_map.add_trace(
        go.Heatmap(
            x=p_arr,
            y=h_arr,
            z=Zone_grid,
            colorscale=[
                [0.00, "#E5E7EB"],
                [0.33, "#93C5FD"],
                [0.66, "#FCA5A5"],
                [1.00, "#10B981"],
            ],
            zmin=0,
            zmax=3,
            colorbar=dict(
                title="설계 판정",
                tickvals=[0, 1, 2, 3],
                ticktext=["미달", "투명만 OK", "파열만 OK", "최적 영역(둘 다 OK)"],
            ),
            hovertemplate="간격 P: %{x:.0f} nm<br>높이 H: %{y:.0f} nm<br>판정 코드: %{z}<extra></extra>",
        )
    )

    fig_map.add_trace(
        go.Scatter(
            x=[pillar_p],
            y=[pillar_h],
            mode="markers+text",
            text=["현재 설계점"],
            textposition="top center",
            marker=dict(size=14, color="#111827", symbol="star"),
            name="현재 설계점",
        )
    )

    fig_map.update_layout(
        xaxis_title="돌기 중심 간격 Pitch (nm)",
        yaxis_title="돌기 높이 H (nm)",
        height=550,
    )
    st.plotly_chart(fig_map, use_container_width=True)
