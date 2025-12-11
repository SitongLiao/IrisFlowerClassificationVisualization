# 鸢尾花三特征三分类 3D GMM 概率密度图
import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
from matplotlib.colors import LinearSegmentedColormap
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import ticker

# 全局配置
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 150
plt.rcParams['axes.grid'] = False
plt.rcParams['legend.framealpha'] = 0.9
plt.rcParams['legend.shadow'] = True
plt.rcParams['text.color'] = '#1F2937'

# 数据加载与预处理
iris = datasets.load_iris()
X_raw = iris.data[:, :3]
feature_names = ['萼片长度', '萼片宽度', '花瓣长度']
y = iris.target

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_raw)
X0, X1, X2 = X_scaled[y == 0], X_scaled[y == 1], X_scaled[y == 2]
class_names = ['Setosa (类别0)', 'Versicolor (类别1)', 'Virginica (类别2)']

# GMM模型拟合
gmm0 = GaussianMixture(n_components=1, random_state=42).fit(X0)
gmm1 = GaussianMixture(n_components=1, random_state=42).fit(X1)
gmm2 = GaussianMixture(n_components=1, random_state=42).fit(X2)

# 生成3D网格
axis_min, axis_max = -2.0, 2.0
n_grid = 80
x_grid, y_grid, z_grid = np.meshgrid(
    np.linspace(axis_min, axis_max, n_grid),
    np.linspace(axis_min, axis_max, n_grid),
    np.linspace(axis_min, axis_max, n_grid))
grid_data = np.c_[x_grid.ravel(), y_grid.ravel(), z_grid.ravel()]

# 计算概率密度
prob0 = np.exp(gmm0.score_samples(grid_data)).reshape(x_grid.shape)
prob1 = np.exp(gmm1.score_samples(grid_data)).reshape(x_grid.shape)
prob2 = np.exp(gmm2.score_samples(grid_data)).reshape(x_grid.shape)

# 红绿蓝配色
cmap0 = LinearSegmentedColormap.from_list('blue', ["#E6F2FF", "#66B2FF", "#1A75FF"])  # 蓝色
cmap1 = LinearSegmentedColormap.from_list('red', ["#FFE6E6", "#FF6666", "#CC0000"])    # 红色
cmap2 = LinearSegmentedColormap.from_list('green', ["#E6FFE6", "#66CC66", "#009900"])  # 绿色
cmap0_contour = LinearSegmentedColormap.from_list('blue_contour', ["#D5E8FF", "#4DA6FF", "#0066CC"])
cmap1_contour = LinearSegmentedColormap.from_list('red_contour', ["#FFD5D5", "#FF4D4D", "#B30000"])
cmap2_contour = LinearSegmentedColormap.from_list('green_contour', ["#D5FFD5", "#4DCC4D", "#008000"])
line_color0 = "#0066CC"
line_color1 = "#B30000"
line_color2 = "#008000"

# 样本点颜色（按距中心距离着色）
def dist_to_center(x, c): return np.sqrt(np.sum((x - c) ** 2, axis=1))
center0, center1, center2 = X0.mean(0), X1.mean(0), X2.mean(0)
dist0 = dist_to_center(X0, center0)
dist1 = dist_to_center(X1, center1)
dist2 = dist_to_center(X2, center2)
dist0_norm = (dist0 - dist0.min()) / (dist0.max() - dist0.min())
dist1_norm = (dist1 - dist1.min()) / (dist1.max() - dist1.min())
dist2_norm = (dist2 - dist2.min()) / (dist2.max() - dist2.min())

colors = np.zeros((len(X_scaled), 3))
colors[y == 0] = cmap0(1 - dist0_norm)[:, :3]
colors[y == 1] = cmap1(1 - dist1_norm)[:, :3]
colors[y == 2] = cmap2(1 - dist2_norm)[:, :3]

# 创建3D画布
fig = plt.figure(figsize=(22, 16))
ax = fig.add_subplot(111, projection='3d')
ax.set_xlim(axis_min, axis_max)
ax.set_ylim(axis_min, axis_max)
ax.set_zlim(axis_min - 0.3 * (axis_max - axis_min), axis_max)
ax.dist = 12
ax.view_init(elev=20, azim=220)

# 坐标轴美化
for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
    axis.pane.fill = False
    axis.pane.set_edgecolor('#E5E7EB')
    axis.line.set_color('#4B5563')
    axis.label.set_color('#1F2937')
    axis.label.set_fontweight('bold')

# 绘制3D概率曲面
z_fixed0 = X0[:, 2].mean()
z_fixed1 = X1[:, 2].mean()
z_fixed2 = X2[:, 2].mean()
z_idx0 = np.argmin(np.abs(z_grid[0, 0, :] - z_fixed0))
z_idx1 = np.argmin(np.abs(z_grid[0, 0, :] - z_fixed1))
z_idx2 = np.argmin(np.abs(z_grid[0, 0, :] - z_fixed2))

ax.plot_surface(
    x_grid[:, :, z_idx0], y_grid[:, :, z_idx0], prob0[:, :, z_idx0],
    cmap=cmap0, alpha=0.4, linewidth=0.2, edgecolor='gray', zorder=3)
ax.plot_surface(
    x_grid[:, :, z_idx1], y_grid[:, :, z_idx1], prob1[:, :, z_idx1],
    cmap=cmap1, alpha=0.4, linewidth=0.2, edgecolor='gray', zorder=3)
ax.plot_surface(
    x_grid[:, :, z_idx2], y_grid[:, :, z_idx2], prob2[:, :, z_idx2],
    cmap=cmap2, alpha=0.4, linewidth=0.2, edgecolor='gray', zorder=3)

# 绘制底部等高线
bottom_z = axis_min - 0.25 * (axis_max - axis_min)
prob0_global = prob0.sum(axis=2)
prob1_global = prob1.sum(axis=2)
prob2_global = prob2.sum(axis=2)
max_global_prob = max(prob0_global.max(), prob1_global.max(), prob2_global.max())
prob0_norm = prob0_global / max_global_prob
prob1_norm = prob1_global / max_global_prob
prob2_norm = prob2_global / max_global_prob

levels = np.concatenate([np.linspace(0.1, 0.5, 8), np.linspace(0.6, 1.0, 3)])
ax.contourf(x_grid[:, :, 0], y_grid[:, :, 0], prob0_norm,
            zdir='z', offset=bottom_z, cmap=cmap0_contour, alpha=0.9, levels=levels, zorder=2)
ax.contourf(x_grid[:, :, 0], y_grid[:, :, 0], prob1_norm,
            zdir='z', offset=bottom_z, cmap=cmap1_contour, alpha=0.85, levels=levels, zorder=3)
ax.contourf(x_grid[:, :, 0], y_grid[:, :, 0], prob2_norm,
            zdir='z', offset=bottom_z, cmap=cmap2_contour, alpha=0.8, levels=levels, zorder=4)

# 等高线轮廓线
ax.contour(x_grid[:, :, 0], y_grid[:, :, 0], prob0_norm,
           zdir='z', offset=bottom_z, colors=line_color0, linewidths=0.4, levels=5, zorder=7)
ax.contour(x_grid[:, :, 0], y_grid[:, :, 0], prob1_norm,
           zdir='z', offset=bottom_z, colors=line_color1, linewidths=0.35, levels=5, zorder=8)
ax.contour(x_grid[:, :, 0], y_grid[:, :, 0], prob2_norm,
           zdir='z', offset=bottom_z, colors=line_color2, linewidths=0.3, levels=5, zorder=9)

# 等高线标签
all_labels = []
fmt = ticker.FormatStrFormatter('%.1f')
cl0_labels = ax.clabel(ax.contour(x_grid[:, :, 0], y_grid[:, :, 0], prob0_norm,
                                  zdir='z', offset=bottom_z, colors=line_color0, linewidths=0.4, levels=5),
                       fmt=fmt, fontsize=7, inline=True, inline_spacing=5, zorder=10)
if cl0_labels is not None:
    all_labels.extend(cl0_labels)
cl1_labels = ax.clabel(ax.contour(x_grid[:, :, 0], y_grid[:, :, 0], prob1_norm,
                                  zdir='z', offset=bottom_z, colors=line_color1, linewidths=0.35, levels=5),
                       fmt=fmt, fontsize=7, inline=True, inline_spacing=5, zorder=10)
if cl1_labels is not None:
    all_labels.extend(cl1_labels)
cl2_labels = ax.clabel(ax.contour(x_grid[:, :, 0], y_grid[:, :, 0], prob2_norm,
                                  zdir='z', offset=bottom_z, colors=line_color2, linewidths=0.3, levels=5),
                       fmt=fmt, fontsize=7, inline=True, inline_spacing=5, zorder=10)
if cl2_labels is not None:
    all_labels.extend(cl2_labels)
for label in all_labels:
    try:
        label.set_bbox(dict(facecolor='white', edgecolor='none', alpha=0.7))
    except:
        pass

# 绘制样本点与中心
ax.scatter(X0[:, 0], X0[:, 1], X0[:, 2], s=40, c=colors[y == 0],
           edgecolors=line_color0, linewidths=0.6, zorder=11, label=class_names[0])
ax.scatter(X1[:, 0], X1[:, 1], X1[:, 2], s=40, c=colors[y == 1],
           edgecolors=line_color1, linewidths=0.6, zorder=11, label=class_names[1])
ax.scatter(X2[:, 0], X2[:, 1], X2[:, 2], s=40, c=colors[y == 2],
           edgecolors=line_color2, linewidths=0.6, zorder=11, label=class_names[2])
ax.scatter(*center0, s=200, c=line_color0, marker='*', edgecolor='white', lw=1.5, zorder=12)
ax.scatter(*center1, s=200, c=line_color1, marker='*', edgecolor='white', lw=1.5, zorder=12)
ax.scatter(*center2, s=200, c=line_color2, marker='*', edgecolor='white', lw=1.5, zorder=12)

# 坐标轴与图例
ax.set_xlabel(f'{feature_names[0]}（标准化）', fontsize=14, labelpad=12, fontweight='bold')
ax.set_ylabel(f'{feature_names[1]}（标准化）', fontsize=14, labelpad=12, fontweight='bold')
ax.set_zlabel(f'{feature_names[2]}（标准化）', fontsize=14, labelpad=12, fontweight='bold')
ax.set_xticks(np.arange(-2.0, 2.1, 0.5))
ax.set_yticks(np.arange(-2.0, 2.1, 0.5))
ax.set_zticks(np.arange(-2.0, 2.1, 0.5))
ax.tick_params(axis='both', labelsize=12, colors='#1F2937', pad=6, width=1.2)
ax.legend(loc='upper right', bbox_to_anchor=(0.98, 0.98),
          fontsize=10, frameon=True, fancybox=True, shadow=True, ncol=2)

# 颜色条
plt.colorbar(plt.cm.ScalarMappable(cmap=cmap0_contour, norm=plt.Normalize(0, 1)),
             ax=ax, shrink=0.6, aspect=20, pad=0.08, orientation='vertical').set_label('类别0概率密度', rotation=270, labelpad=20)
plt.colorbar(plt.cm.ScalarMappable(cmap=cmap1_contour, norm=plt.Normalize(0, 1)),
             ax=ax, shrink=0.6, aspect=20, pad=0.05, orientation='vertical').set_label('类别1概率密度', rotation=270, labelpad=20)
plt.colorbar(plt.cm.ScalarMappable(cmap=cmap2_contour, norm=plt.Normalize(0, 1)),
             ax=ax, shrink=0.6, aspect=20, pad=0.02, orientation='vertical').set_label('类别2概率密度', rotation=270, labelpad=20)

# 标题与保存
plt.suptitle('鸢尾花三特征三分类 3D GMM 概率密度图', fontsize=22, fontweight='bold', y=0.98)
plt.tight_layout()
plt.subplots_adjust(top=0.94, left=0.03, right=0.97, bottom=0.03)
plt.show()