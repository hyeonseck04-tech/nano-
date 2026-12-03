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


metrics = calc_membrane_metrics(H, D_top, D_bot, Pitch, E_2D, eps_crit)

st.title("나노돌기 막 변형·파열 시뮬레이터 & 3D 모델링")
st.caption("그래프는 제외하고 핵심 지표와 2번·3번 3D 모델 이미지를 모두 표시하는 구성입니다.")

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
st.write(
    f"현재 기하 설정 — 높이 H: `{H:.1f} nm`, 상단/하단 직경: `{D_top:.1f} / {D_bot:.1f} nm`, "
    f"간격 Pitch: `{Pitch:.1f} nm`, 시점(elev/azim): `{elev:.0f}° / {azim:.0f}°`"
)

fig_3d = plt.figure(figsize=(8.2, 5.2))
ax_3d = fig_3d.add_subplot(111, projection="3d")

r_top = D_top / 2.0
r_bot = D_bot / 2.0
theta = np.linspace(0.0, 2.0 * np.pi, 36)
z_vals = np.linspace(0.0, H, 16)
TH, ZZ = np.meshgrid(theta, z_vals)
RR = r_bot + (r_top - r_bot) * (ZZ / max(H, 1e-6))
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
        ox + r_top * np.cos(theta),
        oy + r_top * np.sin(theta),
        np.full_like(theta, H),
        color="#0F172A",
        linewidth=0.9,
    )

span = max(Pitch * 1.15, (Pitch + D_bot) * 0.72)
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

# --- 3. 3층 필름 위 나노돌기 3D 모델 ---
st.header("3. 3층 필름 모델")
st.write(
    f"적층 구조 — 1층: `{layer1_mat}` (`{t_layer1:.0f} nm`) / "
    f"2층: `{layer2_mat}` (`{t_layer2:.0f} nm`) / "
    f"3층: `{layer3_mat}` (`{t_layer3:.0f} nm`) + 상단 나노돌기 (`H={H:.0f} nm`, `Pitch={Pitch:.0f} nm`)"
)

material_colors = {
    "PET": "#2563EB",
    "PS": "#EA580C",
    "PUA": "#0D9488",
    "PC": "#7C3AED",
}

total_thick = t_layer1 + t_layer2 + t_layer3
pillar_span = max(Pitch * 1.15, (Pitch + D_bot) * 0.72)
box_xy = max(pillar_span * 1.65, total_thick * 0.9, 80.0)
x_lim = (-box_xy / 2.0, box_xy / 2.0)
y_lim = (-box_xy / 2.0, box_xy / 2.0)

fig_film_3d = plt.figure(figsize=(8.4, 5.6))
ax_film = fig_film_3d.add_subplot(111, projection="3d")

# 1) 3층 필름 블록 적층 (하단 3층 -> 중간 2층 -> 상단 1층, z=0 ~ total_thick)
z_cursor = 0.0
layers_stack = [
    ("L3", layer3_mat, t_layer3),
    ("L2", layer2_mat, t_layer2),
    ("L1", layer1_mat, t_layer1),
]

for tag, mat, thick in layers_stack:
    z_next = z_cursor + thick
    color = material_colors.get(mat, "#475569")
    draw_3d_box(ax_film, x_lim, y_lim, (z_cursor, z_next), facecolor=color, alpha=0.84)
    ax_film.text(
        x_lim[1] + box_xy * 0.05,
        y_lim[0],
        (z_cursor + z_next) / 2.0,
        f"{tag}: {mat} ({thick:.0f}nm)",
        color="#0F172A",
        fontsize=8.5,
        fontweight="bold",
        va="center",
    )
    z_cursor = z_next

# 2) 최상단 필름 표면(z = total_thick) 위에 나노돌기 배열 생성
z_cone_local = np.linspace(0.0, H, 14)
ZZ_cone = total_thick + z_cone_local[:, None] * np.ones((1, len(theta)))
RR_cone = (r_bot + (r_top - r_bot) * (z_cone_local / max(H, 1e-6)))[:, None] * np.ones((1, len(theta)))
TH_cone = np.ones((len(z_cone_local), 1)) * theta[None, :]
norm_cone = z_cone_local[:, None] / max(H, 1e-6) * np.ones((1, len(theta)))

for ox, oy in offsets:
    XX_c = ox + RR_cone * np.cos(TH_cone)
    YY_c = oy + RR_cone * np.sin(TH_cone)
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
        ox + r_top * np.cos(theta),
        oy + r_top * np.sin(theta),
        np.full_like(theta, total_thick + H),
        color="#0F172A",
        linewidth=0.9,
    )

ax_film.set_xlim(x_lim[0], x_lim[1] + box_xy * 0.35)
ax_film.set_ylim(y_lim[0], y_lim[1])
ax_film.set_zlim(0.0, max((total_thick + H) * 1.12, 80.0))
ax_film.set_xlabel("X (nm)", labelpad=8)
ax_film.set_ylabel("Y (nm)", labelpad=8)
ax_film.set_zlabel("Z (nm)", labelpad=8)
ax_film.set_title(f"3D 3-Layer Film + Nanocones (Film: {total_thick:.0f} nm, H: {H:.0f} nm)")
ax_film.view_init(elev=elev, azim=azim)
fig_film_3d.tight_layout()
st.pyplot(fig_film_3d)
plt.close(fig_film_3d)
