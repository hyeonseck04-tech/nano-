import numpy as np
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="3층 항균 나노필름 역학·광학 통합 시뮬레이터",
    layout="wide",
)

# ==========================================
# 0. 물리·광학 계산용 고정 상수 (UI 미노출)
# ==========================================
N_AIR = 1.00                    # 공기 굴절률 (-)
LAMBDA_VIS_NM = 550.0           # 가시광선 기준 파장 (nm)
R_CELL_NM = 500.0               # 대표 세균 반경 기준값 (nm)
MIN_GAP_NM = 5.0                # 돌기 간 최소 유효 간격 하한 (nm)
MIN_TIP_R_NM = 5.0              # 끝단 반경 계산 하한 (nm)
REF_TIP_R_NM = 30.0             # 곡률 집중 기준 끝단 반경 (nm)
MAX_FILL_FACTOR = 0.85          # 원뿔대 충전율 물리 상한 (-)

# 역학/광학 모델 보정 상수
SAG_GEOM_COEFF = 0.35           # 처짐 깊이 기하 계수
SAG_SCALE_COEFF = 12.0          # 처짐 환산 스케일 계수
SHARPNESS_EXP = 0.45            # 끝단 곡률 응력 집중 지수
BENDING_COEFF = 0.004           # 굽힘 강성 저항 계수
HAZE_SCATTER_COEFF = 18.0       # 산란 헤이즈 비례 상수
HAZE_H_EXP = 2.2                # 높이 파장비 지수
HAZE_P_EXP = 1.6                # 피치 파장비 지수
HAZE_FILL_COEFF = 0.5           # 충전율 산란 보정 계수

# 균종별 고정 물성 테이블 (K_A [N/m], eps_crit [-], P_turgor [MPa], W_adh [mJ/m^2], kappa [k_B T])
BACTERIA_DB = {
    "그람음성균 (E. coli 모델)": {
        "K_A": 0.12,
        "eps_crit": 0.045,
        "P_turgor": 0.15,
        "W_adh": 1.8,
        "kappa": 20.0,
    },
    "그람양성균 (S. aureus 모델)": {
        "K_A": 0.35,
        "eps_crit": 0.085,
        "P_turgor": 0.80,
        "W_adh": 2.2,
        "kappa": 65.0,
    },
}

# 소재별 고정 굴절률 테이블
MATERIAL_RI_DB = {
    "PET (n = 1.57)": 1.57,
    "PS (n = 1.59)": 1.59,
    "PMMA (n = 1.49)": 1.49,
    "PC (n = 1.58)": 1.58,
}

st.title("3층(PET-PS-PET) 나노필러 항균 필름: 세균 파열 및 광학 굴절률 시뮬레이터")
st.caption("물리 상수 및 균종별 기준 물성은 내부에 고정하고, 나노 돌기 치수와 적층 조건만으로 항균 파열과 투명도를 평가합니다.")

# ==========================================
# 1. 사이드바: 설계 변수만 노출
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
        f"**적용된 고정 물성 ({bact_preset})**\n"
        f"- 면 팽창 탄성계수 $K_A$: `{bact_props['K_A']} N/m`\n"
        f"- 임계 면적 변형률 $\\varepsilon_{{crit}}$: `{bact_props['eps_crit']*100:.1f} %`\n"
        f"- 팽압 $P_{{turgor}}$: `{bact_props['P_turgor']} MPa`\n"
        f"- 접착 에너지 $W_{{adh}}$: `{bact_props['W_adh']} mJ/m²`\n"
        f"- 굽힘 강성 $\\kappa$: `{bact_props['kappa']} k_B T`"
    )

    st.divider()
    st.header("3. 필름 층 두께 및 소재 굴절률")
    mat_top = st.selectbox("상단 돌기·기재층 소재", list(MATERIAL_RI_DB.keys()), index=0)
    mat_mid = st.selectbox("중간 완충·접착층 소재", list(MATERIAL_RI_DB.keys()), index=1)
    mat_bot = st.selectbox("하단 기재층 소재", list(MATERIAL_RI_DB.keys()), index=0)

    n_pet_top = MATERIAL_RI_DB[mat_top]
    n_ps_mid = MATERIAL_RI_DB[mat_mid]
    n_pet_bot = MATERIAL_RI_DB[mat_bot]

    t_pet_top = st.slider("상단층 두께 (nm)", 100, 1000, 300, 50)
    t_ps_mid = st.slider("중간층 두께 (nm)", 100, 1000, 250, 50)
    t_pet_bot = st.slider("하단층 두께 (nm)", 100, 1000, 350, 50)

    max_haze_limit = st.slider("허용 최대 광학 헤이즈 상한 (%)", 0.5, 5.0, 2.0, 0.1)


# ==========================================
# 2. 물리·광학 계산 함수 (고정 상수 적용)
# ==========================================
def evaluate_film_performance(H, P, R_tip, R_base, props, n1, n2, n3, haze_lim):
    K_A = props["K_A"]
    eps_c = props["eps_crit"]
    P_tur = props["P_turgor"]
    W_adh = props["W_adh"]
    kappa = props["kappa"]

    # 1) 역학 파열 계산
    gap = max(P - 2.0 * R_base, MIN_GAP_NM)
    t_pre = 0.5 * (P_tur * 1e6) * (R_CELL_NM * 1e-9)
    eps_pre = t_pre / K_A

    sag_depth = min(H, SAG_GEOM_COEFF * gap * np.sqrt((W_adh * 1e-3) / K_A) * SAG_SCALE_COEFF)
    sharpness_factor = (REF_TIP_R_NM / max(R_tip, MIN_TIP_R_NM)) ** SHARPNESS_EXP
    bending_resist = 1.0 + BENDING_COEFF * kappa

    half_gap = 0.5 * gap
    geom_stretch = (np.sqrt(half_gap ** 2 + sag_depth ** 2) - half_gap) / half_gap
    eps_max = eps_pre + (geom_stretch * sharpness_factor) / bending_resist

    rupture_ratio = eps_max / eps_c
    is_ruptured = rupture_ratio >= 1.0

    # 2) 광학 굴절률·투과율·헤이즈 계산
    r_avg = 0.5 * (R_tip + R_base)
    fill_factor = min(np.pi * (r_avg ** 2) / (P ** 2), MAX_FILL_FACTOR)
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

    delta_n2 = (n1 - N_AIR) ** 2
    size_param = ((H / LAMBDA_VIS_NM) ** HAZE_H_EXP) * ((P / LAMBDA_VIS_NM) ** HAZE_P_EXP)
    haze_pct = HAZE_SCATTER_COEFF * delta_n2 * size_param * (1.0 + HAZE_FILL_COEFF * fill_factor)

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
    bact_props, n_pet_top, n_ps_mid, n_pet_bot, max_haze_limit,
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
        delta=f"상단 {n_pet_top:.2f} → 공기 {N_AIR:.2f} 완충",
    )

with col4:
    st.metric(
        label="계면 투과율 (반사 손실 반영)",
        value=f"{res['transmittance_pct']:.2f} %",
        delta=f"층간 Δn = {abs(n_pet_top - n_ps_mid):.2f}",
    )

st.divider()

# ==========================================
# 4. 탭 구성: 3D 필름 구조 뷰 & 통합 디자인 맵
# ==========================================
tab_3d, tab_map = st.tabs(["3층 필름 + 나노 돌기 3D 구조", "항균 파열 × 투명도 동시 만족 디자인 맵"])

with tab_3d:
    st.subheader("3층 적층(PET - PS - PET) 및 상단 나노 돌기 3D 시각화")
    fig_3d = go.Figure()

    n_grid = 3
    span = pillar_p * n_grid
    half = span / 2.0

    z_top_surface = 0.0
    z_pet1_bot = -t_pet_top
    z_ps_bot = z_pet1_bot - t_ps_mid
    z_pet2_bot = z_ps_bot - t_pet_bot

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

    add_box_layer(fig_3d, (-half, half), (-half, half), z_pet2_bot, z_ps_bot, "#4A777A", 0.85, f"하단층 ({mat_bot})")
    add_box_layer(fig_3d, (-half, half), (-half, half), z_ps_bot, z_pet1_bot, "#E6A15C", 0.80, f"중간층 ({mat_mid})")
    add_box_layer(fig_3d, (-half, half), (-half, half), z_pet1_bot, z_top_surface, "#3B82F6", 0.35, f"상단층 ({mat_top})")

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
                bact_props, n_pet_top, n_ps_mid, n_pet_bot, max_haze_limit,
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
