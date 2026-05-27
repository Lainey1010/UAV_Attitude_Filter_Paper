import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ================== 输出文件夹 ==================
os.makedirs("figures", exist_ok=True)

# ================== 仿真参数 ==================
np.random.seed(42)

dt = 0.01
t_end = 120
t = np.arange(0, t_end + dt, dt)

A = 20.0          # 姿态角振幅，单位：degree
Omega = 0.08      # 角频率，单位：rad/s
alpha = 0.98      # 互补滤波系数

# ================== 真实姿态角模型 ==================
theta_true = A * np.sin(Omega * t)
omega_true = A * Omega * np.cos(Omega * t)

# ================== 传感器误差模型 ==================
gyro_bias = 0.035
gyro_noise_std = 0.25
acc_noise_std = 2.2

gyro_noise = np.random.normal(0, gyro_noise_std, len(t))
acc_noise = np.random.normal(0, acc_noise_std, len(t))

omega_m = omega_true + gyro_bias + gyro_noise
theta_acc = theta_true + acc_noise

# ================== 陀螺仪积分 ==================
theta_gyro = np.zeros_like(t)
theta_gyro[0] = theta_true[0]

for k in range(1, len(t)):
    theta_gyro[k] = theta_gyro[k - 1] + omega_m[k] * dt

# ================== 互补滤波 ==================
theta_cf = np.zeros_like(t)
theta_cf[0] = theta_acc[0]

for k in range(1, len(t)):
    theta_gyro_pred = theta_cf[k - 1] + omega_m[k] * dt
    theta_cf[k] = alpha * theta_gyro_pred + (1 - alpha) * theta_acc[k]

# ================== RMSE 计算 ==================
def rmse(y_est, y_true):
    return np.sqrt(np.mean((y_est - y_true) ** 2))

rmse_gyro = rmse(theta_gyro, theta_true)
rmse_acc = rmse(theta_acc, theta_true)
rmse_cf = rmse(theta_cf, theta_true)

print("RMSE 结果：")
print(f"陀螺仪积分 RMSE = {rmse_gyro:.4f} degree")
print(f"加速度计估计 RMSE = {rmse_acc:.4f} degree")
print(f"互补滤波 RMSE = {rmse_cf:.4f} degree")

# ================== 保存数据 ==================
data = pd.DataFrame({
    "time_s": t,
    "true_angle_deg": theta_true,
    "gyro_integration_deg": theta_gyro,
    "accelerometer_angle_deg": theta_acc,
    "complementary_filter_deg": theta_cf,
    "gyro_measurement_deg_s": omega_m
})

data.to_csv("attitude_filter_simulation_data.csv", index=False, encoding="utf-8-sig")

rmse_data = pd.DataFrame({
    "method": ["Gyro Integration", "Accelerometer Angle", "Complementary Filter"],
    "RMSE_degree": [rmse_gyro, rmse_acc, rmse_cf]
})

rmse_data.to_csv("rmse_results.csv", index=False, encoding="utf-8-sig")

# ================== 画图设置：科研论文风格 ==================
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["axes.unicode_minus"] = False

plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 600

plt.rcParams["axes.titlesize"] = 15
plt.rcParams["axes.labelsize"] = 13
plt.rcParams["xtick.labelsize"] = 11
plt.rcParams["ytick.labelsize"] = 11
plt.rcParams["legend.fontsize"] = 10

plt.rcParams["axes.linewidth"] = 1.0
plt.rcParams["lines.linewidth"] = 2.0

# 色盲友好科研配色
COLORS = {
    "true": "#0072B2",   # blue
    "gyro": "#D55E00",   # vermillion
    "acc":  "#999999",   # gray
    "cf":   "#009E73",   # green
    "a90":  "#CC79A7",   # reddish purple
    "a95":  "#E69F00",   # orange
    "a98":  "#009E73",   # green
    "a99":  "#56B4E9"    # sky blue
}


def format_axes(title, xlabel="Time (s)", ylabel="Angle (deg)"):
    plt.title(title, pad=10)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)

    ax = plt.gca()
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.35)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.legend(frameon=False)
    plt.tight_layout()


def save_figure(name):
    # 同时保存 PNG 和 PDF，LaTeX 中建议优先插 PDF
    plt.savefig(f"figures/{name}.png", dpi=600, bbox_inches="tight")
    plt.savefig(f"figures/{name}.pdf", bbox_inches="tight")
    plt.close()


# ================== 图 5-1 陀螺仪积分对比 ==================
plt.figure(figsize=(8.8, 5.0))

plt.plot(
    t, theta_true,
    color=COLORS["true"],
    linestyle="-",
    linewidth=2.4,
    label="True Angle"
)

plt.plot(
    t, theta_gyro,
    color=COLORS["gyro"],
    linestyle="--",
    linewidth=2.0,
    label="Gyro Integration"
)

format_axes("Gyroscope Integration vs. True Angle")
save_figure("gyro_integration")


# ================== 图 5-2 加速度计角度对比 ==================
plt.figure(figsize=(8.8, 5.0))

plt.plot(
    t, theta_true,
    color=COLORS["true"],
    linestyle="-",
    linewidth=2.4,
    label="True Angle"
)

plt.plot(
    t, theta_acc,
    color=COLORS["acc"],
    linestyle="-",
    linewidth=1.0,
    alpha=0.65,
    label="Accelerometer Angle"
)

format_axes("Accelerometer Angle vs. True Angle")
save_figure("acc_angle")


# ================== 图 5-3 互补滤波总对比 ==================
plt.figure(figsize=(9.2, 5.2))

plt.plot(
    t, theta_true,
    color=COLORS["true"],
    linestyle="-",
    linewidth=2.6,
    label="True Angle"
)

plt.plot(
    t, theta_gyro,
    color=COLORS["gyro"],
    linestyle="--",
    linewidth=1.8,
    label="Gyro Integration"
)

plt.plot(
    t, theta_acc,
    color=COLORS["acc"],
    linestyle="-",
    linewidth=0.9,
    alpha=0.40,
    label="Accelerometer Angle"
)

plt.plot(
    t, theta_cf,
    color=COLORS["cf"],
    linestyle="-.",
    linewidth=2.2,
    label="Complementary Filter"
)

format_axes("Comparison of Attitude Estimation Methods")
save_figure("complementary_filter")


# ================== 图 5-4 不同 alpha 对比 ==================
alpha_values = [0.90, 0.95, 0.98, 0.99]
alpha_results = {}

for a in alpha_values:
    theta_temp = np.zeros_like(t)
    theta_temp[0] = theta_acc[0]

    for k in range(1, len(t)):
        theta_gyro_pred = theta_temp[k - 1] + omega_m[k] * dt
        theta_temp[k] = a * theta_gyro_pred + (1 - a) * theta_acc[k]

    alpha_results[a] = theta_temp

alpha_color_map = {
    0.90: COLORS["a90"],
    0.95: COLORS["a95"],
    0.98: COLORS["a98"],
    0.99: COLORS["a99"]
}

plt.figure(figsize=(9.2, 5.2))

plt.plot(
    t, theta_true,
    color=COLORS["true"],
    linestyle="-",
    linewidth=2.6,
    label="True Angle"
)

for a in alpha_values:
    plt.plot(
        t,
        alpha_results[a],
        color=alpha_color_map[a],
        linewidth=1.7,
        label=fr"$\alpha={a:.2f}$"
    )

format_axes("Complementary Filter Results with Different Coefficients")
save_figure("alpha_comparison")


# ================== 图 5-5 RMSE 柱状图 ==================
plt.figure(figsize=(6.8, 4.8))

methods = ["Gyro\nIntegration", "Accelerometer\nAngle", "Complementary\nFilter"]
values = [rmse_gyro, rmse_acc, rmse_cf]
bar_colors = [COLORS["gyro"], COLORS["acc"], COLORS["cf"]]

bars = plt.bar(methods, values, color=bar_colors, width=0.55)

plt.ylabel("RMSE (deg)")
plt.title("RMSE Comparison of Different Methods", pad=10)

ax = plt.gca()
ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.35)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

for bar, value in zip(bars, values):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        value + 0.04,
        f"{value:.3f}",
        ha="center",
        va="bottom",
        fontsize=10
    )

plt.tight_layout()
save_figure("rmse_comparison")