import os
import numpy as np
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)

# ================== 数据 ==================
categories = [
    "Real-time\nPerformance",
    "Noise\nSuppression",
    "Drift\nSuppression",
    "Estimation\nAccuracy",
    "Implementation\nSimplicity",
    "Computational\nEfficiency"
]

scores = {
    "Complementary Filter": [5, 3, 4, 3, 5, 5],
    "Mahony Filter": [4, 4, 4, 4, 4, 4],
    "Madgwick Filter": [4, 4, 4, 4, 4, 4],
    "Kalman Filter": [3, 5, 5, 5, 2, 2]
}

colors = {
    "Complementary Filter": "#009E73",
    "Mahony Filter": "#0072B2",
    "Madgwick Filter": "#D55E00",
    "Kalman Filter": "#CC79A7"
}

# ================== 雷达图角度 ==================
N = len(categories)
angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
angles += angles[:1]

# ================== 科研绘图风格 ==================
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["savefig.dpi"] = 600

fig = plt.figure(figsize=(8, 8))
ax = plt.subplot(111, polar=True)

# 起始角度放在正上方
ax.set_theta_offset(np.pi / 2)
ax.set_theta_direction(-1)

# 维度标签
ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, fontsize=11)

# 半径刻度
ax.set_rlabel_position(0)
ax.set_yticks([1, 2, 3, 4, 5])
ax.set_yticklabels(["1", "2", "3", "4", "5"], fontsize=10)
ax.set_ylim(0, 5)

# 网格
ax.grid(True, linestyle="--", alpha=0.4)

# 绘制每种算法
for method, values in scores.items():
    vals = values + values[:1]
    ax.plot(angles, vals, linewidth=2.2, label=method, color=colors[method])
    ax.fill(angles, vals, alpha=0.12, color=colors[method])

ax.set_title("Comprehensive Performance Comparison of Attitude Filters", pad=28, fontsize=15)
ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), frameon=False)

plt.tight_layout()
plt.savefig("figures/filter_radar_comparison.png", bbox_inches="tight")
plt.close()

print("图 4-3 已生成：figures/filter_radar_comparison.png")