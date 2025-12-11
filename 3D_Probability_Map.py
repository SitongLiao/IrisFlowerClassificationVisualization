# ----------------------------------------------
# 鸢尾花三特征二分类 3D GMM 概率密度图
# 底部等高线完整显示（基于 z 轴积分的全局分布）
# ----------------------------------------------
import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
from matplotlib.colors import LinearSegmentedColormap
from mpl_toolkits.mplot3d import Axes3D   # noqa: F401
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

# 全局美化
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 150
plt.rcParams['axes.grid'] = False
plt.rcParams['legend.framealpha'] = 0.9
plt.rcParams['legend.shadow'] = True
plt.rcParams['text.color'] = '#1F2937'

# 数据准备
iris = datasets.load_iris()
X_raw = iris.data[:, :3]
feature_names = ['萼片长度', '萼片宽度', '花瓣长度']
y = np.where(iris.target == 0, 0, 1)  

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_raw)
X0, X1 = X_scaled[y == 0], X_scaled[y == 1]
class_names = ['Setosa (类别0)', '非Setosa (类别1)']

# GMM 拟合
gmm0 = GaussianMixture(n_components=1, random_state=42).fit(X0)
gmm1 = GaussianMixture(n_components=1, random_state=42).fit(X1)

# 3D 网格（加密网格提升等高线精度）
axis_min, axis_max = -2.0, 2.0
n_grid = 60 
x_grid, y_grid, z_grid = np.meshgrid(
    np.linspace(axis_min, axis_max, n_grid),
    np.linspace(axis_min, axis_max, n_grid),
    np.linspace(axis_min, axis_max, n_grid))
grid_data = np.c_[x_grid.ravel(), y_grid.ravel(), z_grid.ravel()]

# 概率密度
prob0 = np.exp(gmm0.score_samples(grid_data)).reshape(x_grid.shape)
prob1 = np.exp(gmm1.score_samples(grid_data)).reshape(x_grid.shape)

# 颜色映射
cmap0 = LinearSegmentedColormap.from_list('blue_cmap', ["#C6E4F8", "#183DB4"])
cmap1 = LinearSegmentedColormap.from_list('red_cmap', ["#FFFFFF", '#B91C1C'])

# 样本点颜色（按距中心距离着色）
def dist_to_center(x, c): return np.sqrt(np.sum((x - c) ** 2, axis=1))
center0, center1 = X0.mean(0), X1.mean(0)
dist0 = dist_to_center(X0, center0)
dist1 = dist_to_center(X1, center1)
dist0_norm = (dist0 - dist0.min()) / (dist0.max() - dist0.min())
dist1_norm = (dist1 - dist1.min()) / (dist1.max() - dist1.min())
colors = np.zeros((len(X_scaled), 3))
colors[y == 0] = cmap0(1 - dist0_norm)[:, :3]
colors[y == 1] = cmap1(1 - dist1_norm)[:, :3]

# 3D 画布
fig = plt.figure(figsize=(18, 12))
ax = fig.add_subplot(111, projection='3d')
ax.set_xlim(axis_min, axis_max)
ax.set_ylim(axis_min, axis_max)
ax.set_zlim(axis_min - 0.2 * (axis_max - axis_min), axis_max)  # 进一步下拉 Z 轴，避免遮挡等高线
ax.dist = 14
for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
    axis.pane.fill = False
    axis.pane.set_edgecolor('#E5E7EB')
    axis.line.set_color('#9CA3AF')

# 3D 概率曲面（固定 z 切片）
z_fixed0 = X0[:, 2].mean()
z_fixed1 = X1[:, 2].mean()
z_idx0 = np.argmin(np.abs(z_grid[0, 0, :] - z_fixed0))
z_idx1 = np.argmin(np.abs(z_grid[0, 0, :] - z_fixed1))

surf0 = ax.plot_surface(
    x_grid[:, :, z_idx0], y_grid[:, :, z_idx0], prob0[:, :, z_idx0],
    cmap=cmap0, alpha=0.6, linewidth=0.3, edgecolor='gray', zorder=3)
surf1 = ax.plot_surface(
    x_grid[:, :, z_idx1], y_grid[:, :, z_idx1], prob1[:, :, z_idx1],
    cmap=cmap1, alpha=0.6, linewidth=0.3, edgecolor='gray', zorder=3)

# -------------------------- 关键修改：底部等高线完整化 --------------------------
bottom_z = axis_min - 0.15 * (axis_max - axis_min)  # 调整底部高度，确保完整显示
levels = 20  # 增加等高线层级，提升细节

# 1. 对 z 轴积分（求和），得到 x-y 平面的全局累积概率（完整反映 3D 分布）
prob0_global = prob0.sum(axis=2)  # 沿 z 轴求和，shape=(n_grid, n_grid)
prob1_global = prob1.sum(axis=2)

# 2. 全局归一化（两个类别用同一标尺，对比更清晰）
max_global_prob = max(prob0_global.max(), prob1_global.max())
prob0_norm = prob0_global / max_global_prob
prob1_norm = prob1_global / max_global_prob

# 3. 创建更深的蓝色颜色映射（专门用于底部等高线）
cmap0_dark = LinearSegmentedColormap.from_list('blue_cmap_dark', ["#93C5FD", "#1E40AF", "#1E3A8A"])
cmap0_dark_contour = LinearSegmentedColormap.from_list('blue_cmap_dark_contour', ["#1D4ED8", "#1E40AF", "#1E3A8A"])

# 4. 绘制完整等高线（使用全局累积概率，而非单一切片）
# 填充色（类别0在上方，避免遮挡）- 修改蓝色部分使用更深的颜色映射
ct0 = ax.contourf(x_grid[:, :, 0], y_grid[:, :, 0], prob0_norm,
                  zdir='z', offset=bottom_z, cmap=cmap0_dark, alpha=0.9,  # 增加透明度到0.9
                  levels=np.linspace(0, 1, levels), zorder=2)
ct1 = ax.contourf(x_grid[:, :, 0], y_grid[:, :, 0], prob1_norm,
                  zdir='z', offset=bottom_z, cmap=cmap1, alpha=0.8,
                  levels=np.linspace(0, 1, levels), zorder=1)

# 边界线（蓝色等高线使用更粗的线宽和更深的颜色）
cl0 = ax.contour(x_grid[:, :, 0], y_grid[:, :, 0], prob0_norm,
                 zdir='z', offset=bottom_z, colors='#1E3A8A', linewidths=1.2,  # 加深颜色，增加线宽
                 levels=8, zorder=3)
cl1 = ax.contour(x_grid[:, :, 0], y_grid[:, :, 0], prob1_norm,
                 zdir='z', offset=bottom_z, colors='#A60A0A', linewidths=0.8,
                 levels=8, zorder=3)

# 等高线标签（调整字体大小和间距，避免重叠）
ax.clabel(cl0, fmt='%.1f', fontsize=7, inline=True, inline_spacing=5)
ax.clabel(cl1, fmt='%.1f', fontsize=7, inline=True, inline_spacing=5)
# ------------------------------------------------------------------------------

# 样本点 & 中心
ax.scatter(X0[:, 0], X0[:, 1], X0[:, 2], s=40, c=colors[y == 0],
           edgecolors='#0F172A', linewidths=0.7, zorder=5, label=class_names[0])
ax.scatter(X1[:, 0], X1[:, 1], X1[:, 2], s=40, c=colors[y == 1],
           edgecolors='#374151', linewidths=0.7, zorder=5, label=class_names[1])
ax.scatter(*center0, s=200, c="#1E3A8A", marker='*', edgecolor='w', lw=2, zorder=6, label='类别0中心')  # 加深中心点颜色
ax.scatter(*center1, s=200, c="#A60A0A", marker='*', edgecolor='w', lw=2, zorder=6, label='类别1中心')

# 坐标轴
ax.set_xlabel(f'{feature_names[0]}（标准化）', fontsize=13, labelpad=10, fontweight='bold')
ax.set_ylabel(f'{feature_names[1]}（标准化）', fontsize=13, labelpad=10, fontweight='bold')
ax.set_zlabel(f'{feature_names[2]}（标准化）', fontsize=13, labelpad=10, fontweight='bold')
ticks = np.arange(-2.0, 2.1, 0.5)
ax.set_xticks(ticks); ax.set_yticks(ticks); ax.set_zticks(ticks)
ax.tick_params(axis='both', labelsize=12, colors='#4B5563', pad=5)
ax.view_init(elev=25, azim=230)  
ax.legend(loc='upper right', bbox_to_anchor=(0.98, 0.98),
          fontsize=11, frameon=True, fancybox=True, shadow=True)

# 颜色条
cbar0 = plt.colorbar(plt.cm.ScalarMappable(cmap=cmap0_dark, norm=plt.Normalize(0, 1)),
                     ax=ax, shrink=0.5, aspect=15, pad=0.08, orientation='vertical')
cbar0.set_label('类别0全局概率密度（归一化）', rotation=270, fontweight='bold', labelpad=15)
cbar1 = plt.colorbar(plt.cm.ScalarMappable(cmap=cmap1, norm=plt.Normalize(0, 1)),
                     ax=ax, shrink=0.5, aspect=15, pad=0.04, orientation='vertical')
cbar1.set_label('类别1全局概率密度（归一化）', rotation=270, fontweight='bold', labelpad=15)

plt.suptitle('鸢尾花数据三特征二分类 3D 概率密度图（GMM）',
             fontsize=20, fontweight='bold', y=0.98, color='#1F2937')

# 保存 & 显示
plt.tight_layout()
plt.subplots_adjust(top=0.94, left=0.03, right=0.97, bottom=0.03)
plt.show()