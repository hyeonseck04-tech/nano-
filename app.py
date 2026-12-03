import math
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

st.set_page_config(
    page_title="나노돌기 시뮬레이션 & 3D 모델링",
    layout="wide",
)

# --- 사이드바 설정 ---
st.sidebar.header("1. 나노돌기 기하 치수")
H = st.sidebar.slider("돌기 높이 H (nm)", min_value=50.0, max_value=450.0, value=200.0, step=5.0)
D_top = st.sidebar.slider("상단 직경 D_top (nm)", min_value=10.0, max_value=160.0, value=60.0, step=2.0)
D_bot = st.sidebar.slider("하단 직경 D_bot (nm)", min_value=20.0, max_value=220.0, value=100.0, step=2.0)
Pitch = st.sidebar.slider("돌기 간격 Pitch (nm)", min_value=80.0, max_value=800.0, value=170.0, step=5.0)

st.sidebar.header("2. 막 물성 및 파열 기준")
E_2D = st.sidebar.slider("2D 탄성 계수 E_2D (mN/m)", min_value=50.0, max_value=500.0, value=200.0, step=5.0)
eps_crit = st.sidebar.slider("임계 면적 변형률 ε_crit (%)", min_value=0.5, max_value=20.0, value=4.0, step=0.1)

st.sidebar.header("3. 3층 필름 성분·두께 및 2번 3D 시점")
layer1_mat = st.sidebar.selectbox("1층(상단) 성분", ["PET", "PS", "PUA", "PC"], index=0)
layer2_mat = st.sidebar.selectbox("2층(중간) 성분", ["PS", "PET", "PUA", "PC"], index=0)
layer3_mat = st.sidebar.selectbox("3층(하단) 성분", ["PET", "PS", "PUA", "PC"], index=0)

t_layer1 = st.sidebar.slider("1층(상단) 두께 t_layer1 (nm)", min_value=5.0, max_value=120.0, value=30.0, step=1.0)
t_layer2 = st.sidebar.slider("2층(중간) 두께 t_layer2 (nm)", min_value=5.0, max_value=120.0, value=30.0, step=1.0)
t_layer3 = st.sidebar.slider("3층(하단) 두께 t_layer3 (nm)", min_value=5.0, max_value=120.0, value=30.0, step=1.0)

elev = st.sidebar.slider("2번 모델 앙각 elev (deg)", min_value=5.0, max_value=75.0, value=24.0, step=1.0)
azim = st.sidebar.slider("2번 모델 방위각 azim (deg)", min_value=-180.0, max_value=180.0, value=-55.0, step=1.0)


def calc_membrane_metrics(
    h_nm: float,
    d_top_nm: float,
    d_bot_nm: float,
    pitch_nm: float,
    e_2d: float,
    eps_crit_pct: float,
):
    r_cell = pitch_nm / math.sqrt(math.pi)
    r_top = d_top_nm / 2.0
    r_bot = d_bot_nm / 2.0

    z_ratios = np.linspace(0.01, 1.0, 200)
    strains_pct = []
    rupture_z = None

    base_area = math.pi * (r_cell ** 2)
    for zr in z_ratios:
        z_nm = zr * h_nm
        r_at_z = r_top + (r_bot - r_top) * zr
        slant = math.hypot(max(r_bot - r_at_z, 0.0), z_nm)
        deformed_area = base_area + math.pi * (r_at_z + r_top) * slant * 0.5
        strain_pct = max((deformed_area - base_area) / base_area * 100.0, 0.0)
        strains_pct.append(strain_pct)
        if rupture_z is None and strain_pct >= eps_crit_pct:
            rupture_z = z_nm

    max_strain_pct = float(max(strains_pct)) if strains_pct else 0.0
    max_tension_mnm = e_2d * (max_strain_pct / 100.0)
    crit_tension_mnm = e_2d * (eps_crit_pct / 100.0)
    is_ruptured = max_strain_pct >= eps_crit_pct

    return {
        "r_cell": r_cell,
        "max_strain_pct": max_strain_pct,
        "max_tension_mnm": max_tension_mnm,
        "crit_tension_mnm": crit_tension_mnm,
        "is_ruptured": is_ruptured,
        "rupture_z": rupture_z,
    }


metrics = calc_membrane_metrics(H, D_top, D_bot, Pitch, E_2D, eps_crit)

st.title("나노돌기 막 변형·파열 시뮬레이터 & 3D 모델링")
st.caption("그래프는 제외하고 핵심 지표와 2번·3번 모델 이미지를 모두 표시하는 구성입니다.")

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("단위 셀 등가 반경", f"{metrics['r_cell']:.2f} nm")
with col2:
    st.metric("최대 면적 변형률", f"{metrics['max_strain_pct']:.2f} %", delta=f"임계 {eps_crit:.1f}%")
with col3:
    st.metric("최대 막 장력", f"{metrics['max_tension_mnm']:.2f} mN/m", delta=f"임계 {metrics['crit_tension_mnm']:.1f} mN/m")
with col4:
    if metrics["is_ruptured"] and metrics["rupture_z"] is not None:
        pct_h = (metrics["rupture_z"] / H) * 100.0
        st.metric("파열 판정", "RUPTURE (파열)", delta=f"{metrics['rupture_z']:.1f} nm ({pct_h:.1f}%)")
    else:
        st.metric("파열 판정", "INTACT (미파열)", delta="임계 미만")

st.divider()

# --- 2. 나노 구조 3D 모델링 (와이어프레임·그라데이션 표면 스타일) ---
st.header("2. 나노 구조 3D 모델링")
st.write(
    f"현재 기하 설정 — 높이 H: `{H:.1f} nm`, 상단/하단 직경: `{D_top:.1f} / {D_bot:.1f} nm`, "
    f"간격 Pitch: `{Pitch:.1f} nm`, 시점(elev/azim): `{elev:.0f}° / {azim:.0f}°`"
)

fig_3d = plt.figure(figsize=(8.0, 5.2))
ax_3d = fig_3d.add_subplot(111, projection="3d")

r_top = D_top / 2.0
r_bot = D_bot / 2.0
n_theta = 36
n_z = 16
theta = np.linspace(0.0, 2.0 * np.pi, n_theta)
z_vals = np.linspace(0.0, H, n_z)
TH, ZZ = np.meshgrid(theta, z_vals)
RR = r_bot + (r_top - r_bot) * (ZZ / max(H, 1e-6))

# 높이(Z)에 따른 컬러맵 그라데이션 + 격자선 적용
norm_z = ZZ / max(H, 1e-6)
cmap = plt.cm.viridis

offsets = [
    (-Pitch / 2.0, -Pitch / 2.0),
    (Pitch / 2.0, -Pitch / 2.0),
    (-Pitch / 2.0, Pitch / 2.0),
    (Pitch / 2.0, Pitch / 2.0),
]

for ox, oy in offsets:
    XX = ox + RR * np.cos(TH)
    YY = oy + RR * np.sin(TH)
    facecolors = cmap(norm_z)
    ax_3d.plot_surface(
        XX,
        YY,
        ZZ,
        facecolors=facecolors,
        rstride=2,
        cstride=3,
        edgecolor="#1E293B",
        linewidth=0.35,
        alpha=0.92,
        antialiased=True,
    )
    # 상단 캡 표시
    top_x = ox + r_top * np.cos(theta)
    top_y = oy + r_top * np.sin(theta)
    ax_3d.plot(top_x, top_y, np.full_like(theta, H), color="#0F172A", linewidth=0.9)

# 기저면 격자
span = max(Pitch * 1.15, (Pitch + D_bot) * 0.72)
grid_1d = np.linspace(-span, span, 11)
GX, GY = np.meshgrid(grid_1d, grid_1d)
ax_3d.plot_wireframe(GX, GY, np.zeros_like(GX), color="#94A3B8", linewidth=0.5, alpha=0.45)

ax_3d.set_xlim(-span, span)
ax_3d.set_ylim(-span, span)
ax_3d.set_zlim(0.0, max(H * 1.15, 60.0))
ax_3d.set_xlabel("X (nm)")
ax_3d.set_ylabel("Y (nm)")
ax_3d.set_zlabel("Height Z (nm)")
ax_3d.set_title(f"3D Nanocone Array (H={H:.0f} nm, D_top={D_top:.0f} nm, D_bot={D_bot:.0f} nm, Pitch={Pitch:.0f} nm)")
ax_3d.view_init(elev=elev, azim=azim)
st.pyplot(fig_3d)
plt.close(fig_3d)

st.divider()

# --- 3. 3층 필름 모델 ---
st.header("3. 3층 필름 모델")
st.write(
    f"적층 구조 — 1층: `{layer1_mat}` (`{t_layer1:.0f} nm`) / "
    f"2층: `{layer2_mat}` (`{t_layer2:.0f} nm`) / "
    f"3층: `{layer3_mat}` (`{t_layer3:.0f} nm`)"
)

material_colors = {
    "PET": "#2563EB",
    "PS": "#EA580C",
    "PUA": "#0D9488",
    "PC": "#7C3AED",
}

fig_film, ax_film = plt.subplots(figsize=(7.5, 3.0))
layers_info = [
    ("Layer 1 (Top)", layer1_mat, t_layer1),
    ("Layer 2 (Mid)", layer2_mat, t_layer2),
    ("Layer 3 (Bot)", layer3_mat, t_layer3),
]

y_cursor = 0.0
for label, mat, thick in layers_info:
    y_bottom = y_cursor - thick
    color = material_colors.get(mat, "#475569")
    rect = plt.Rectangle(
        (0.0, y_bottom),
        100.0,
        thick,
        facecolor=color,
        edgecolor="#0F172A",
        linewidth=1.0,
        alpha=0.88,
    )
    ax_film.add_patch(rect)
    ax_film.text(
        50.0,
        y_bottom + thick / 2.0,
        f"{label}: {mat} ({thick:.0f} nm)",
        ha="center",
        va="center",
        color="white",
        fontsize=9.5,
        fontweight="bold",
    )
    y_cursor = y_bottom

total_thick = t_layer1 + t_layer2 + t_layer3
pad = max(total_thick * 0.06, 4.0)
ax_film.set_xlim(0.0, 100.0)
ax_film.set_ylim(-total_thick - pad, pad)
ax_film.set_xticks([])
ax_film.set_ylabel("Thickness (nm)")
ax_film.set_title(f"3-Layer Film Cross Section (Total: {total_thick:.0f} nm)")
st.pyplot(fig_film)
plt.close(fig_film)
