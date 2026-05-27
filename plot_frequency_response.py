import os
import numpy as np
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)

# ================== 参数设置 ==================
# tau 是互补滤波时间常数，可理解为低通/高通分界附近的时间尺度
tau = 1.0

# 频率范围，单位 Hz
f = np.linspace(0.001, 5.0, 1000)
w = 2 * np.pi * f

# 一阶低通和高通幅频响应
H_acc = 1 / np.sqrt(1 + (w * tau) ** 2)
H_gyro = (w * tau) / np.sqrt(1 + (w * tau) ** 2)

# 截止频率
fc = 1 / (2 * np.pi * tau)

# ================== 科研绘图风格 ==================
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["savefig.dpi"] = 600

color_acc = "#0072B2"
color_gyro = "#D55E00"
color_sum = "#009E73"

plt.figure(figsize=(8.8, 5.2))
ax = plt.gca()

ax.plot(f, H_acc, color=color_acc, linewidth=2.4, label="Accelerometer Low-pass")
ax.plot(f, H_gyro, color=color_gyro, linewidth=2.4, linestyle="--", label="Gyroscope High-pass")
ax.plot(f, H_acc + H_gyro, color=color_sum, linewidth=1.6, linestyle=":", label="Sum of Responses")

ax.axvline(fc, color="black", linestyle="-.", linewidth=1.2)
ax.text(fc + 0.05, 0.52, r"$f_c=\frac{1}{2\pi\tau}$", fontsize=12)

ax.set_title("Frequency Complementarity of Complementary Filter", pad=10)
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Gain")

ax.set_ylim(0, 1.45)
ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.35)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(frameon=False)

plt.tight_layout()
plt.savefig("figures/complementary_frequency_response.png", bbox_inches="tight")
plt.close()

print("图 4-2 已生成：figures/complementary_frequency_response.png")