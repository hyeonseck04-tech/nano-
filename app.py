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
H = st.sidebar.slider("돌기 높이 H (nm)", min_value=50.0, max_value=600.0, value=300.0, step=5.0)
Pitch = st.sidebar.slider("돌기 중심 간격 Pitch (nm)", min_value=80.0, max_value=800.0, value=220.0, step=5.0)
R_tip = st.sidebar.slider("돌기 상단 반경 R_tip (nm)", min_value=5.0, max_value=120.0, value=25.0, step=1.0)
R_base = st.sidebar.slider("돌기 하단 반경 R_base (nm)", min_value=10.0, max_value=180.0, value=55.0, step=1.0)

st.sidebar.header("2. 막 물성 및 파열 기준")
E_2D = st.sidebar.slider("2D 탄성 계수 E_2D (mN/m)", min_value=50.0, max_value=500.0, value=120.0, step=5.0)
eps_crit = st.sidebar.slider("임계 면적 변형률 ε_crit (%)", min_value=0.5, max_value=20.0, value=4.5, step=0.1)

st.sidebar.header("3. 3층 필름 성분·두께 및 3D 시점")
layer1_mat = st.sidebar.selectbox("상단층(1층) 소재", ["PET", "PS", "PUA", "PC"], index=0)
layer2_mat = st.sidebar.selectbox("중간층(2층) 소재", ["PS", "PET", "PUA", "PC"], index=0)
layer3_mat = st.sidebar.selectbox("하단층(3층) 소재", ["PET", "PS", "PUA", "PC"], index=0)

t_layer1 = st.sidebar.slider("상단층 두께 (nm)", min_value=20.0, max_value=1000.0, value=300.0, step=10.0)
t_layer2 = st.sidebar.slider("중간층 두께 (nm)", min_value=20.0, max_value=1000.0, value=250.0, step=10.0)
t_layer3 = st.sidebar.slider("하단층 두께 (nm)", min_value=20.0, max_value=1000.0, value=350.0, step=10.0)

elev = st.sidebar.slider("3D 시점 앙각 elev (deg)", min_value=5.0, max_value=75.0, value=24.0, step=1.0)
azim = st.sidebar.slider("3D 시점 방위각 azim (deg)", min_value=-180.0, max_value=180.0, value=-55.0, step=1.0)


def calc_membrane_metrics(
    h_nm: float,
    r_tip_nm: float,
    r_base_nm: float,
    pitch_nm: float,
    e_2d: float,
    eps_crit_pct: float,
):
    r_cell = pitch_nm / math.sqrt(math.pi)
    z_ratios = np.linspace(0.01, 1.0, 200)
    strains_pct = []
    rupture_z = None

    base_area = math.pi * (r_cell ** 2)
    for zr in z_ratios:
        z_nm = zr * h_nm
        r_at_z = r_base_nm + (r_tip_nm - r_base_nm) * zr
        slant = math.hypot(max(r_base_nm - r_at_z, 0.0), z_nm)
        deformed_area = base_area + math.pi * (r_base_nm + r_at_z) * slant * 0.5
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


def draw_3d_box(ax, x_range, y_range, z_range, facecolor, edgecolor="#0F172A", alpha=0.88):
    x0, x1 = x_range
    y0, y1 = y_range
    z0, z1 = z_range

    faces = [
        np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0]]),
        np.array([[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]]),
        np.array([[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]]),
        np.array([[x0, y1, z0], [x1, y1, z0], [x1, y1, z1], [x0, y1, z1]]),
        np.array([[x0, y0, z0], [x0, y1, z0], [x0, y1, z1], [x0, y0, z1]]),
        np.array([[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]]),
    ]
    for face in faces:
        xs = face[:, 0].reshape(2, 2)
        ys = face[:, 1].reshape(2, 2)
        zs = face[:, 2].reshape(2, 2)
        ax.plot_surface(
            xs,
            ys,
            zs,
            color=facecolor,
            edgecolor=edgecolor,
            linewidth=0.6,
            alpha=alpha,
            shade=True,
        )


metrics = calc_membrane_metrics(H, R_tip, R_base, Pitch, E_2D, eps_crit)

st.title("나노돌기 막 변형·파열 시뮬레이터 & 3D 모델링")
st.caption("그래프는 제외하고 핵심 지표와 2번·3번 3D 모델 이미지를 표시합니다.")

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

# --- 2. 나노 구조 3D 모델링 ---
st.header("2. 나노 구조 3D 모델링")

fig_3d = plt.figure(figsize=(8.0, 5.0))
ax_3d = fig_3d.add_subplot(111, projection="3d")

theta = np.linspace(0.0, 2.0 * np.pi, 36)
z_vals = np.linspace(0.0, H, 16)
TH, ZZ = np.meshgrid(theta, z_vals)
RR = R_base + (R_tip - R_base) * (ZZ / max(H, 1e-6))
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
    ax_3d.plot_surface(
        XX,
        YY,
        ZZ,
        facecolors=cmap(norm_z),
        rstride=2,
        cstride=3,
        edgecolor="#1E293B",
        linewidth=0.35,
        alpha=0.92,
        antialiased=True,
    )
    ax_3d.plot(
        ox + R_tip * np.cos(theta),
        oy + R_tip * np.sin(theta),
        np.full_like(theta, H),
        color="#0F172A",
        linewidth=0.9,
    )

span = max(Pitch * 1.15, (Pitch + 2.0 * R_base) * 0.72)
grid_1d = np.linspace(-span, span, 11)
GX, GY = np.meshgrid(grid_1d, grid_1d)
ax_3d.plot_wireframe(GX, GY, np.zeros_like(GX), color="#94A3B8", linewidth=0.5, alpha=0.45)

ax_3d.set_xlim(-span, span)
ax_3d.set_ylim(-span, span)
ax_3d.set_zlim(0.0, max(H * 1.15, 60.0))
ax_3d.set_xlabel("X (nm)", labelpad=8)
ax_3d.set_ylabel("Y (nm)", labelpad=8)
ax_3d.set_zlabel("Z (nm)", labelpad=8)
ax_3d.set_title(f"3D Nanocone Array (H={H:.0f} nm, Pitch={Pitch:.0f} nm)")
ax_3d.view_init(elev=elev, azim=azim)
fig_3d.tight_layout()
st.pyplot(fig_3d)
plt.close(fig_3d)

st.divider()

# --- 3. 3층 필름 단면 + 상단 나노돌기 3D 모델 ---
st.header("3. 3층 필름 모델")

material_colors = {
    "PET": "#2563EB",
    "PS": "#EA580C",
    "PUA": "#0D9488",
    "PC": "#7C3AED",
}

total_thick = t_layer1 + t_layer2 + t_layer3
pillar_span = max(Pitch * 1.15, (Pitch + 2.0 * R_base) * 0.72)
box_x = max(pillar_span * 1.6, 120.0)
# 단면 깊이를 얇게 잡아 3층 단면과 위 돌기가 한눈에 보이게 구성
section_y = max(min(Pitch * 0.45, 160.0), 60.0)

x_lim = (-box_x / 2.0, box_x / 2.0)
y_lim = (-section_y / 2.0, section_y / 2.0)

fig_film_3d = plt.figure(figsize=(8.4, 5.4))
ax_film = fig_film_3d.add_subplot(111, projection="3d")

# 3층 필름 단면 블록 적층: 하단층 -> 중간층 -> 상단층
z_cursor = 0.0
layers_stack = [
    ("Bottom", layer3_mat, t_layer3),
    ("Mid", layer2_mat, t_layer2),
    ("Top", layer1_mat, t_layer1),
]

for tag, mat, thick in layers_stack:
    z_next = z_cursor + thick
    color = material_colors.get(mat, "#475569")
    draw_3d_box(ax_film, x_lim, y_lim, (z_cursor, z_next), facecolor=color, alpha=0.86)
    ax_film.text(
        x_lim[1] + box_x * 0.04,
        y_lim[1],
        (z_cursor + z_next) / 2.0,
        f"{tag}: {mat} ({thick:.0f}nm)",
        color="#0F172A",
        fontsize=8.5,
        fontweight="bold",
        va="center",
    )
    z_cursor = z_next

# 상단층 윗면(z = total_thick) 위에 나노돌기 배치
z_cone_local = np.linspace(0.0, H, 14)
ZZ_cone = total_thick + z_cone_local[:, None] * np.ones((1, len(theta)))
RR_cone = (R_base + (R_tip - R_base) * (z_cone_local / max(H, 1e-6)))[:, None] * np.ones((1, len(theta)))
TH_cone = np.ones((len(z_cone_local), 1)) * theta[None, :]
norm_cone = z_cone_local[:, None] / max(H, 1e-6) * np.ones((1, len(theta)))

cone_x_positions = [-Pitch / 2.0, Pitch / 2.0]
for cx in cone_x_positions:
    XX_c = cx + RR_cone * np.cos(TH_cone)
    YY_c = RR_cone * np.sin(TH_cone)
    ax_film.plot_surface(
        XX_c,
        YY_c,
        ZZ_cone,
        facecolors=cmap(norm_cone),
        rstride=2,
        cstride=3,
        edgecolor="#1E293B",
        linewidth=0.35,
        alpha=0.95,
        antialiased=True,
    )
    ax_film.plot(
        cx + R_tip * np.cos(theta),
        R_tip * np.sin(theta),
        np.full_like(theta, total_thick + H),
        color="#0F172A",
        linewidth=0.9,
    )

ax_film.set_xlim(x_lim[0], x_lim[1] + box_x * 0.35)
ax_film.set_ylim(-max(section_y, R_base * 1.5), max(section_y, R_base * 1.5))
ax_film.set_zlim(0.0, max((total_thick + H) * 1.12, 80.0))
ax_film.set_xlabel("X (nm)", labelpad=8)
ax_film.set_ylabel("Y (nm)", labelpad=8)
ax_film.set_zlabel("Z (nm)", labelpad=8)
ax_film.set_title(f"3D 3-Layer Film Cross-Section + Nanocones (Total Film: {total_thick:.0f} nm)")
ax_film.view_init(elev=elev, azim=azim)
fig_film_3d.tight_layout()
st.pyplot(fig_film_3d)
plt.close(fig_film_3d)
