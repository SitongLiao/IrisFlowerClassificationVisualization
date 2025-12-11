import numpy as np
import matplotlib.pyplot as plt
from sklearn import svm
from sklearn.svm import SVC
from sklearn import model_selection
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.colors import LinearSegmentedColormap
import matplotlib as mpl

# ----------------------------------------------
# 1. 全局美化配置
# ----------------------------------------------
plt.rcParams.update({
    'figure.facecolor': '#E9ECEF',       
    'font.sans-serif': ['SimHei', 'Arial'],
    'axes.unicode_minus': False,
    'figure.dpi': 180,                 
    'axes.grid': False,
    'legend.framealpha': 0.9,
    'legend.shadow': True,
    'text.color': '#1F2937',
    'axes.labelcolor': '#1F2937',
    'xtick.color': '#4B5563',
    'ytick.color': '#4B5563',
    'axes.facecolor': '#E9ECEF'         
})

# ----------------------------------------------
# 2. 加载数据与预处理
# ----------------------------------------------
iris = load_iris()
feature_names = ['萼片长度', '花瓣长度', '花瓣宽度']
X_raw = iris.data[:, [0, 2, 3]]
y = iris.target
class_names = ['Setosa (类别0)', 'Versicolor (类别1)', 'Virginica (类别2)']

# 数据标准化
scaler = StandardScaler()
X = scaler.fit_transform(X_raw)

# 数据信息统计
sample_counts = [sum(y==i) for i in range(3)]

# 分割训练集和测试集
indices = np.arange(len(X))
X_train, X_test, y_train, y_test, idx_train, idx_test = model_selection.train_test_split(
    X, y, indices, random_state=1, test_size=0.3
)

# 创建掩码
train_mask = np.isin(indices, idx_train)
test_mask = np.isin(indices, idx_test)

# ----------------------------------------------
# 3. SVM模型构建与训练
# ----------------------------------------------
def classifier():
    clf = svm.SVC(C=0.5,
                  kernel='linear',
                  decision_function_shape='ovr',
                  random_state=42)
    return clf

clf = classifier()
clf.fit(X_train, y_train.ravel())

# ----------------------------------------------
# 4. 模型评估
# ----------------------------------------------
def print_accuracy(clf, X_train, y_train, X_test, y_test):
    print('='*60)
    print('模型性能评估')
    print('='*60)
    train_acc = clf.score(X_train, y_train)
    test_acc = clf.score(X_test, y_test)
    print(f'训练集准确率: {train_acc:.3f}')
    print(f'测试集准确率: {test_acc:.3f}')
    
    y_train_pred = clf.predict(X_train)
    y_test_pred = clf.predict(X_test)
    
    print('\n训练集分类报告:')
    print(classification_report(y_train, y_train_pred, target_names=class_names, digits=3))
    
    print('测试集分类报告:')
    print(classification_report(y_test, y_test_pred, target_names=class_names, digits=3))

print_accuracy(clf, X_train, y_train, X_test, y_test)

# 获取模型参数
w = clf.coef_
b = clf.intercept_

# 类别对定义
class_pairs = [
    (0, 1, 'Setosa-Versicolor'),
    (0, 2, 'Setosa-Virginica'),
    (1, 2, 'Versicolor-Virginica')
]

# ----------------------------------------------
# 5. RGB颜色系统
# ----------------------------------------------
class_colors = [
    "#C6E9FA",  # 极浅蓝色
    "#CEF6CE",  # 极浅绿色
    "#FCD0D0"   # 极浅红色
]

class_colors_deep = [
    '#1976D2',  # 深蓝色（
    '#388E3C',  # 深绿色
    '#D32F2F'   # 深红色
]

cmap0 = LinearSegmentedColormap.from_list('blue_cmap', ['#F0F7FF', '#1976D2'])
cmap1 = LinearSegmentedColormap.from_list('green_cmap', ['#F0FFF0', '#388E3C'])
cmap2 = LinearSegmentedColormap.from_list('red_cmap', ['#FFF0F0', '#D32F2F'])

# ----------------------------------------------
# 6. 距离计算与颜色映射
# ----------------------------------------------
def min_distance_to_decision(x):
    distances = []
    for i in range(len(w)):
        numerator = np.abs(w[i, 0]*x[0] + w[i, 1]*x[1] + w[i, 2]*x[2] + b[i])
        denominator = np.sqrt(np.sum(w[i]**2))
        distances.append(numerator / denominator)
    return min(distances)

distances = np.array([min_distance_to_decision(X[i]) for i in range(len(X))])
distances_norm = (distances - distances.min()) / (distances.max() - distances.min())

colors = np.zeros((len(X), 3))
for i in range(len(X)):
    if y[i] == 0:
        colors[i] = cmap0(0.2 + 0.8 * (1 - distances_norm[i]))[:3]
    elif y[i] == 1:
        colors[i] = cmap1(0.2 + 0.8 * (1 - distances_norm[i]))[:3]
    else:
        colors[i] = cmap2(0.2 + 0.8 * (1 - distances_norm[i]))[:3]

# ----------------------------------------------
# 7. 决策空间网格
# ---------------------------------------------
axis_min, axis_max = -2.5, 2.5
grid_res = 30
xx, yy, zz = np.meshgrid(
    np.linspace(axis_min, axis_max, grid_res),
    np.linspace(axis_min, axis_max, grid_res),
    np.linspace(axis_min, axis_max, grid_res)
)
grid_points = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
grid_pred = clf.predict(grid_points)

# ----------------------------------------------
# 8. 主可视化绘制
# ----------------------------------------------
fig = plt.figure(figsize=(18, 12))
ax = fig.add_subplot(111, projection='3d')

# 坐标轴范围
ax.set_xlim(axis_min, axis_max)
ax.set_ylim(axis_min, axis_max)
ax.set_zlim(axis_min, axis_max)

# 背景面板：进一步加深为中浅灰色（#E9ECEF）
ax.xaxis.set_pane_color((0.91, 0.93, 0.94, 1.0))
ax.yaxis.set_pane_color((0.91, 0.93, 0.94, 1.0))
ax.zaxis.set_pane_color((0.91, 0.93, 0.94, 1.0))
ax.xaxis.pane.set_edgecolor('#D0D0D0')
ax.yaxis.pane.set_edgecolor('#D0D0D0')
ax.zaxis.pane.set_edgecolor('#D0D0D0')

# 相机视角
ax.view_init(elev=30, azim=220)
ax.dist = 13

# 坐标轴线条
for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
    axis.line.set_color('#C0C0C0')
    axis.line.set_linewidth(1.0)

# ----------------------------------------------
# 9. 决策空间填充
# ----------------------------------------------
for class_idx in range(3):
    class_grid_mask = grid_pred == class_idx
    class_points = grid_points[class_grid_mask]
    
    if len(class_points) > 0:
        ax.scatter(
            class_points[:, 0], class_points[:, 1], class_points[:, 2],
            c=class_colors[class_idx],
            alpha=0.12,  
            s=6,
            edgecolors='none',
            zorder=0
        )

# ----------------------------------------------
# 10. 决策面绘制
# ----------------------------------------------
xx_plane, yy_plane = np.meshgrid(np.linspace(axis_min, axis_max, 100),
                                 np.linspace(axis_min, axis_max, 100))

for i, (class1, class2, pair_name) in enumerate(class_pairs):
    zz_plane = (-w[i, 0] * xx_plane - w[i, 1] * yy_plane - b[i]) / w[i, 2]
    
    # 决策面颜色加深
    ax.plot_surface(xx_plane, yy_plane, zz_plane,
                    color='#C8C8C8',
                    alpha=0.3,
                    edgecolor='none',
                    linewidth=0,
                    antialiased=True,
                    shade=True,
                    zorder=2)
    
    edge_mask = (xx_plane == xx_plane.min()) | (xx_plane == xx_plane.max()) | \
               (yy_plane == yy_plane.min()) | (yy_plane == yy_plane.max())
    if np.any(edge_mask):
        ax.plot_trisurf(xx_plane[edge_mask], yy_plane[edge_mask], zz_plane[edge_mask],
                        color='#BBBBBB', alpha=0.4, edgecolor='none', zorder=3)

# ----------------------------------------------
# 11. 决策面网格
# ----------------------------------------------
xx_wire, yy_wire = np.meshgrid(np.linspace(axis_min, axis_max, 20),
                               np.linspace(axis_min, axis_max, 20))

for i in range(len(w)):
    zz_wire = (-w[i, 0] * xx_wire - w[i, 1] * yy_wire - b[i]) / w[i, 2]
    ax.plot_wireframe(xx_wire, yy_wire, zz_wire,
                      color='#E0E0E0',
                      alpha=0.2,
                      linewidths=0.2,
                      rstride=1, cstride=1,
                      zorder=1)

# ----------------------------------------------
# 12. 数据点绘制
# ----------------------------------------------
for i in range(3):
    mask = (y == i) & train_mask
    ax.scatter(X[mask, 0], X[mask, 1], X[mask, 2],
               s=80,
               c=colors[mask],
               alpha=0.98,
               edgecolors='#121212', 
               linewidth=1.3,
               zorder=5,
               label=f'{class_names[i]} (训练集)')

for i in range(3):
    mask = (y == i) & test_mask
    if np.any(mask):
        edge_color = class_colors_deep[i]  
    else:
        edge_color = '#2D3748'
    ax.scatter(X[mask, 0], X[mask, 1], X[mask, 2],
               s=180,
               facecolors='none',
               edgecolors=edge_color,
               linewidth=3.0, 
               zorder=6,
               label=f'{class_names[i]} (测试集)')

centers = [X[y==i].mean(axis=0) for i in range(3)]
for i, (center, color) in enumerate(zip(centers, class_colors_deep)):
    ax.scatter(center[0], center[1], center[2],
               s=500,
               c=color,
               alpha=0.95,
               edgecolors='white',
               linewidth=3.2,
               marker='*',
               zorder=7,
               label=f'{class_names[i]} 中心')

# ----------------------------------------------
# 13. 颜色条优化
# ----------------------------------------------
cbar_ax = fig.add_axes([0.02, 0.25, 0.02, 0.35])
cbar_data = np.linspace(0, 1, 100).reshape(-1, 1)
cbar_colors = np.vstack([
    cmap0(0.2 + 0.8 * (1 - cbar_data)),
    cmap1(0.2 + 0.8 * (1 - cbar_data)),
    cmap2(0.2 + 0.8 * (1 - cbar_data))
])
combined_cmap = LinearSegmentedColormap.from_list('combined_rgb', cbar_colors)

cbar = plt.colorbar(plt.cm.ScalarMappable(cmap=combined_cmap),
                    cax=cbar_ax, orientation='vertical')
cbar.set_label('到最近决策面的距离', fontsize=10, fontweight='bold',  
               rotation=270, labelpad=16)
cbar.set_ticks([0, 0.5, 1])
cbar.set_ticklabels(['远（浅）', '中等', '近（深）'], fontsize=9)  
cbar.ax.tick_params(labelsize=9)
cbar.ax.set_facecolor('#E9ECEF') 
cbar.outline.set_edgecolor('#D0D0D0')

# ----------------------------------------------
# 14. 坐标轴优化
# ----------------------------------------------
ax.set_xlabel(f'{feature_names[0]}\n（标准化）', fontsize=11, labelpad=10, fontweight='bold')
ax.set_ylabel(f'{feature_names[1]}\n（标准化）', fontsize=11, labelpad=10, fontweight='bold')
ax.set_zlabel(f'{feature_names[2]}\n（标准化）', fontsize=11, labelpad=10, fontweight='bold')

ticks = np.arange(-2.0, 2.1, 0.5)
ax.set_xticks(ticks)
ax.set_yticks(ticks)
ax.set_zticks(ticks)
ax.tick_params(axis='both', labelsize=9, colors='#374151', pad=5, length=5)  

plt.suptitle('鸢尾花数据三特征三分类SVM 3D可视化',
             fontsize=20, fontweight='bold', y=0.98, color='#1F2937')

# ----------------------------------------------
# 15. 图例优化
# ----------------------------------------------
ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1.0),
          fontsize=8,  
          frameon=True, fancybox=True,
          shadow=True,
          borderpad=0.5, 
          labelspacing=0.4, 
          handlelength=1.2,
          handletextpad=0.4,
          markerscale=0.8,  
          ncol=1,
          facecolor='#E9ECEF',
          edgecolor='#D0D0D0')

# ----------------------------------------------
# 16. 保存与显示
# ----------------------------------------------
plt.subplots_adjust(top=0.92, left=0.05, right=0.80) 

# 保存高清图片
plt.savefig('iris_3d_svm_final_optimized.png', dpi=450, bbox_inches='tight',
            facecolor='#E9ECEF', edgecolor='none')
plt.savefig('iris_3d_svm_final_optimized_transparent.png', dpi=450, bbox_inches='tight',
            facecolor='none', edgecolor='none')

print(f"\n✅ 最终优化版三分类3D图已保存！")
print(f"🎯 模型性能：训练集准确率={clf.score(X_train, y_train):.2%} | 测试集准确率={clf.score(X_test, y_test):.2%}")

plt.show()