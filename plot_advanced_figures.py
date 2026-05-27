import os
import numpy as np
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)

# ================== 基础仿真数据 ==================
np.random.seed(42)

dt = 0.01
t_end = 120
t = np.arange(0, t_end + dt, dt)

A = 20.0
Omega = 0.08
alpha = 0.98

theta_true = A * np.sin(Omega * t)
omega_true = A * Omega * np.cos(Omega * t)

gyro_bias = 0.035
gyro_noise_std = 0.25
acc_noise_std = 2.2

omega_m = omega_true + gyro_bias + np.random.normal(0, gyro_noise_std, len(t))
theta_acc = theta_true + np.random.normal(0, acc_noise_std, len(t))

# ================== 陀螺仪积分 ==================
theta_gyro = np.zeros_like(t)
theta_gyro[0] = theta_true[0]

for k in range(1, len(t)):
    theta_gyro[k] = theta_gyro[k - 1] + omega_m[k] * dt

# ================== 互补滤波 ==================
theta_cf = np.zeros_like(t)
theta_cf[0] = theta_acc[0]

for k in range(1, len(t)):
    pred = theta_cf[k - 1] + omega_m[k] * dt
    theta_cf[k] = alpha * pred + (1 - alpha) * theta_acc[k]


def rmse(y_est, y_true):
    return np.sqrt(np.mean((y_est - y_true) ** 2))


# ================== 科研绘图风格 ==================
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["savefig.dpi"] = 600

COLORS = {
    "gyro": "#D55E00",
    "acc": "#999999",
    "cf": "#009E73",
}


def clean_axes(ax):
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# ==================================================
# 图 5-2：不同方法姿态估计误差随时间变化
# ==================================================
error_gyro = np.abs(theta_gyro - theta_true)
error_acc = np.abs(theta_acc - theta_true)
error_cf = np.abs(theta_cf - theta_true)

plt.figure(figsize=(9.2, 5.2))
ax = plt.gca()

ax.plot(t, error_gyro, color=COLORS["gyro"], linewidth=1.7, label="Gyro Integration")
ax.plot(t, error_acc, color=COLORS["acc"], linewidth=1.0, alpha=0.75, label="Accelerometer")
ax.plot(t, error_cf, color=COLORS["cf"], linewidth=2.0, label="Complementary Filter")

ax.fill_between(t, 0, error_cf, color=COLORS["cf"], alpha=0.15)

ax.set_title("Absolute Error of Different Attitude Estimation Methods", pad=10)
ax.set_xlabel("Time (s)")
ax.set_ylabel("Absolute Error (deg)")
clean_axes(ax)
ax.legend(frameon=False)

plt.tight_layout()
plt.savefig("figures/error_time_comparison.png", bbox_inches="tight")
plt.close()


# ==================================================
# 图 5-3：滤波系数与加速度计噪声强度对 RMSE 的影响
# ==================================================
alpha_values = np.linspace(0.90, 0.995, 20)
acc_noise_values = np.linspace(0.5, 5.0, 18)

rmse_map = np.zeros((len(acc_noise_values), len(alpha_values)))

for i, noise_std in enumerate(acc_noise_values):
    for j, a in enumerate(alpha_values):
        np.random.seed(100 + i * 10 + j)

        omega_m_temp = omega_true + gyro_bias + np.random.normal(0, gyro_noise_std, len(t))
        theta_acc_temp = theta_true + np.random.normal(0, noise_std, len(t))

        theta_est = np.zeros_like(t)
        theta_est[0] = theta_acc_temp[0]

        for k in range(1, len(t)):
            pred = theta_est[k - 1] + omega_m_temp[k] * dt
            theta_est[k] = a * pred + (1 - a) * theta_acc_temp[k]

        rmse_map[i, j] = rmse(theta_est, theta_true)

plt.figure(figsize=(8.8, 5.8))
ax = plt.gca()

im = ax.imshow(
    rmse_map,
    origin="lower",
    aspect="auto",
    cmap="viridis",
    extent=[alpha_values[0], alpha_values[-1], acc_noise_values[0], acc_noise_values[-1]]
)

cbar = plt.colorbar(im)
cbar.set_label("RMSE (deg)")

ax.set_title("Influence of Alpha and Accelerometer Noise on RMSE", pad=10)
ax.set_xlabel(r"Complementary Filter Coefficient $\alpha$")
ax.set_ylabel("Accelerometer Noise Std (deg)")

plt.tight_layout()
plt.savefig("figures/alpha_noise_heatmap.png", bbox_inches="tight")
plt.close()


# ==================================================
# 图 5-4：不同姿态估计方法误差分布箱线图
# ==================================================
plt.figure(figsize=(7.2, 5.2))
ax = plt.gca()

data = [error_gyro, error_acc, error_cf]

box = ax.boxplot(
    data,
    labels=["Gyro\nIntegration", "Accelerometer", "Complementary\nFilter"],
    patch_artist=True,
    showfliers=False,
    widths=0.55
)

box_colors = [COLORS["gyro"], COLORS["acc"], COLORS["cf"]]

for patch, color in zip(box["boxes"], box_colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.55)

for median in box["medians"]:
    median.set_color("black")
    median.set_linewidth(1.3)

ax.set_title("Error Distribution of Different Methods", pad=10)
ax.set_ylabel("Absolute Error (deg)")
clean_axes(ax)

plt.tight_layout()
plt.savefig("figures/error_distribution_boxplot.png", bbox_inches="tight")
plt.close()


print("创新图已生成：")
print("figures/error_time_comparison.png")
print("figures/alpha_noise_heatmap.png")
print("figures/error_distribution_boxplot.png")