# ----------------------------------------------
# 1. 导包
# ----------------------------------------------
import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import classification_report  

# 全局美化配置
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 150
plt.rcParams['axes.grid'] = False
plt.rcParams['legend.framealpha'] = 0.9
plt.rcParams['legend.shadow'] = True
plt.rcParams['text.color'] = '#1F2937'

# ----------------------------------------------
# 2. 加载数据
# ----------------------------------------------
iris = datasets.load_iris()
X_raw = iris.data[:, :3]
feature_names = ['萼片长度', '萼片宽度', '花瓣长度']
y = np.where(iris.target == 0, 0, 1)

scaler = StandardScaler()
X = scaler.fit_transform(X_raw)

class_names = ['Setosa (类别0)', '非Setosa (类别1)']
sample_counts = [sum(y==0), sum(y==1)]
feature_means = [X[:, i].mean().round(3) for i in range(3)]
feature_stds = [X[:, i].std().round(3) for i in range(3)]

# ----------------------------------------------
# 3. 训练模型+评估
# ----------------------------------------------
clf = LogisticRegression(penalty='l2', C=1e4, solver='lbfgs', random_state=42)
clf.fit(X, y)
w1, w2, w3 = clf.coef_[0]
b = clf.intercept_[0]
accuracy = clf.score(X, y)

# 模型评估
y_pred = clf.predict(X)
report = classification_report(y, y_pred, target_names=['Setosa', '非Setosa'], output_dict=True)
precision_0, recall_0, f1_0 = report['Setosa']['precision'], report['Setosa']['recall'], report['Setosa']['f1-score']
precision_1, recall_1, f1_1 = report['非Setosa']['precision'], report['非Setosa']['recall'], report['非Setosa']['f1-score']

decision_eq = f"决策面：{w1:.3f}x₁ + {w2:.3f}x₂ + {w3:.3f}x₃ + {b:.3f} = 0"

# ----------------------------------------------
# 4. 计算到决策面的距离
# ----------------------------------------------
def distance_to_decision(x1, x2, x3):
    numerator = np.abs(w1 * x1 + w2 * x2 + w3 * x3 + b)
    denominator = np.sqrt(w1**2 + w2**2 + w3**2)
    return numerator / denominator

distances = np.array([distance_to_decision(X[i, 0], X[i, 1], X[i, 2]) for i in range(len(X))])
distances_norm = (distances - distances.min()) / (distances.max() - distances.min())

# ----------------------------------------------
# 5. 自定义颜色映射
# ----------------------------------------------
cmap0 = LinearSegmentedColormap.from_list('blue_cmap', ['#E0F2FE', '#1E40AF'])
cmap1 = LinearSegmentedColormap.from_list('red_cmap', ['#FEE2E2', '#B91C1C'])

colors = np.zeros((len(X), 3))
for i in range(len(X)):
    if y[i] == 0:
        colors[i] = cmap0(1 - distances_norm[i])[:3]
    else:
        colors[i] = cmap1(1 - distances_norm[i])[:3]

# ----------------------------------------------
# 6. 3D画布
# ----------------------------------------------
fig = plt.figure(figsize=(18, 12))
ax = fig.add_subplot(111, projection='3d')

axis_min, axis_max = -2.0, 2.0
ax.set_xlim(axis_min, axis_max)
ax.set_ylim(axis_min, axis_max)
ax.set_zlim(axis_min, axis_max)

ax.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.9))
ax.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.9))
ax.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.9))
ax.dist = 14  

# ----------------------------------------------
# 7. 绘制决策面
# ----------------------------------------------
x1_grid = np.linspace(axis_min, axis_max, 150)
x2_grid = np.linspace(axis_min, axis_max, 150)
xx, yy = np.meshgrid(x1_grid, x2_grid)
zz = -(w1 * xx + w2 * yy + b) / w3

ax.plot_surface(xx, yy, zz,
                color='#808080',
                alpha=0.3,
                edgecolor='none',
                linewidth=0,
                antialiased=True,
                shade=True,
                zorder=2)

edge_mask = (xx == xx.min()) | (xx == xx.max()) | (yy == yy.min()) | (yy == yy.max())
ax.plot_trisurf(xx[edge_mask], yy[edge_mask], zz[edge_mask],
                color='#606060', alpha=0.5, edgecolor='none', zorder=3)

# ----------------------------------------------
# 8. 绘制背景网格
# ----------------------------------------------
x1_wire = np.linspace(axis_min, axis_max, 20)
x2_wire = np.linspace(axis_min, axis_max, 20)
xx_wire, yy_wire = np.meshgrid(x1_wire, x2_wire)
zz_wire = -(w1 * xx_wire + w2 * yy_wire + b) / w3

ax.plot_wireframe(xx_wire, yy_wire, zz_wire,
                  color='#D3D3D3',
                  alpha=0.25,
                  linewidths=0.4,
                  rstride=1, cstride=1,
                  zorder=1)

# ----------------------------------------------
# 9. 绘制散点
# ----------------------------------------------
scatter0 = ax.scatter(X[y == 0, 0], X[y == 0, 1], X[y == 0, 2],
                      s=40,
                      c=colors[y == 0],
                      alpha=0.95,
                      edgecolors='#0F172A',
                      linewidth=0.7,
                      zorder=5,
                      label=f'{class_names[0]}')

scatter1 = ax.scatter(X[y == 1, 0], X[y == 1, 1], X[y == 1, 2],
                      s=40,
                      c=colors[y == 1],
                      alpha=0.95,
                      edgecolors='#374151',
                      linewidth=0.7,
                      zorder=5,
                      label=f'{class_names[1]}')

# 类别中心
center_0 = [X[y==0, i].mean() for i in range(3)]
center_1 = [X[y==1, i].mean() for i in range(3)]
ax.scatter(center_0[0], center_0[1], center_0[2],
           s=200, c="#042387", alpha=0.8, edgecolors='white', linewidth=2,
           marker='*', zorder=6, label='类别0中心')
ax.scatter(center_1[0], center_1[1], center_1[2],
           s=200, c="#A60A0A", alpha=0.8, edgecolors='white', linewidth=2,
           marker='*', zorder=6, label='类别1中心')

# ----------------------------------------------
# 10. 距离颜色条
# ----------------------------------------------
cbar_ax = fig.add_axes([0.02, 0.2, 0.02, 0.4])
cbar_data = np.linspace(0, 1, 100).reshape(-1, 1)
cbar_colors = np.vstack([cmap0(1 - cbar_data), cmap1(1 - cbar_data)])
cbar = plt.colorbar(plt.cm.ScalarMappable(cmap=LinearSegmentedColormap.from_list('combined', cbar_colors)),
                    cax=cbar_ax, orientation='vertical')
cbar.set_label('到决策面的距离', fontsize=11, fontweight='bold', rotation=270, labelpad=15)
cbar.set_ticks([0, 0.5, 1])
cbar.set_ticklabels(['远（浅）', '中等', '近（深）'])
cbar.ax.tick_params(labelsize=10)

# ----------------------------------------------
# 11. 坐标轴优化
# ----------------------------------------------
ax.set_xlabel(f'{feature_names[0]}（标准化）', fontsize=13, labelpad=10, fontweight='bold')
ax.set_ylabel(f'{feature_names[1]}（标准化）', fontsize=13, labelpad=10, fontweight='bold')
ax.set_zlabel(f'{feature_names[2]}（标准化）', fontsize=13, labelpad=10, fontweight='bold')

# 刻度优化
ticks = np.arange(-2.0, 2.1, 0.5)
ax.set_xticks(ticks)
ax.set_yticks(ticks)
ax.set_zticks(ticks)
ax.tick_params(axis='both', labelsize=12, colors='#4B5563', pad=5)

# 视角优化
ax.view_init(elev=30, azim=240)

# 坐标轴美化
ax.xaxis.pane.fill = False
ax.yaxis.pane.fill = False
ax.zaxis.pane.fill = False
ax.xaxis.pane.set_edgecolor('#E5E7EB')
ax.yaxis.pane.set_edgecolor('#E5E7EB')
ax.zaxis.pane.set_edgecolor('#E5E7EB')
ax.xaxis.line.set_color('#9CA3AF')
ax.yaxis.line.set_color('#9CA3AF')
ax.zaxis.line.set_color('#9CA3AF')
ax.xaxis.line.set_linewidth(1.2)

# ----------------------------------------------
# 12. 标题与图例
# ----------------------------------------------
plt.suptitle('鸢尾花数据三特征二分类3D可视化',
             fontsize=20, fontweight='bold', y=0.98, color='#1F2937')

ax.legend(
    loc='upper left',  
    bbox_to_anchor=(1.18, 0.98), 
    fontsize=11,
    frameon=True,
    fancybox=True,
    shadow=True,
    borderpad=0.8,
    labelspacing=0.6,
    handlelength=1.5, 
    handletextpad=0.8 
)

# ----------------------------------------------
# 13. 保存+显示
# ----------------------------------------------
plt.tight_layout()
plt.subplots_adjust(top=0.92, left=0.05, right=0.82)

print(f"📊 数据信息：{class_names[0]} {sample_counts[0]}个，{class_names[1]} {sample_counts[1]}个")
print(f"🎯 模型性能：准确率={accuracy:.2%} | 类别0 F1={f1_0:.2%} | 类别1 F1={f1_1:.2%}")
plt.show()