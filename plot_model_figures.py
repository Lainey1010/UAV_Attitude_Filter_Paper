import os
import numpy as np
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)

# ================== 仿真参数 ==================
np.random.seed(42)

dt = 0.01
t_end = 120
t = np.arange(0, t_end + dt, dt)

# 陀螺仪零偏与噪声
gyro_bias = 0.035          # deg/s
gyro_noise_std = 0.25      # deg/s

# 三种误差情况
error_no_bias = np.zeros_like(t)
error_bias_only = gyro_bias * t

gyro_noise = np.random.normal(0, gyro_noise_std, len(t))
error_bias_noise = np.zeros_like(t)

for k in range(1, len(t)):
    error_bias_noise[k] = error_bias_noise[k - 1] + (gyro_bias + gyro_noise[k]) * dt

# ================== 科研绘图风格 ==================
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["savefig.dpi"] = 600

COLORS = {
    "no_bias": "#0072B2",
    "bias": "#D55E00",
    "bias_noise": "#009E73"
}

plt.figure(figsize=(8.8, 5.2))
ax = plt.gca()

ax.plot(t, error_no_bias, color=COLORS["no_bias"], linewidth=2.0, label="No Bias")
ax.plot(t, error_bias_only, color=COLORS["bias"], linestyle="--", linewidth=2.2, label="Bias Only")
ax.plot(t, error_bias_noise, color=COLORS["bias_noise"], linewidth=1.8, label="Bias + Noise")

ax.set_title("Gyroscope Bias-Induced Integration Drift", pad=10)
ax.set_xlabel("Time (s)")
ax.set_ylabel("Angle Error (deg)")

ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.35)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(frameon=False)

plt.tight_layout()
plt.savefig("figures/gyro_bias_drift_model.png", bbox_inches="tight")
plt.close()

print("图 3-1 已生成：figures/gyro_bias_drift_model.png")