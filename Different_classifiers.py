from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# 加载Iris数据集
iris = load_iris()
X = iris.data[:, 2:]  # 选择后两个特征：花瓣长度和花瓣宽度
y = iris.target

# 划分数据集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 定义要比较的分类器
classifiers = {
    'Logistic Regression': LogisticRegression(max_iter=200, random_state=42),
    'SVM (RBF Kernel)': SVC(kernel='rbf', probability=True, random_state=42),
    'K-Neighbors (K=3)': KNeighborsClassifier(n_neighbors=3),
    'Decision Tree': DecisionTreeClassifier(max_depth=3, random_state=42)
}

# 设置颜色和类别名称
class_colors = ['yellow', 'green', 'blue']  
class_names = ['Setosa', 'Versicolor', 'Virginica']

# 创建网格点
xx, yy = np.meshgrid(np.arange(X[:, 0].min() - 1, X[:, 0].max() + 1, 0.1),
                     np.arange(X[:, 1].min() - 1, X[:, 1].max() + 1, 0.1))

# 对每个分类器创建四图布局
for clf_name, classifier in classifiers.items():
    print(f"训练分类器: {clf_name}")
    
    # 训练模型
    classifier.fit(X_train, y_train)
    
    # 使用 predict_proba 方法获取每个点的概率
    probs = classifier.predict_proba(np.c_[xx.ravel(), yy.ravel()])
    probs = probs.reshape(xx.shape[0], xx.shape[1], 3)  

    fig, axs = plt.subplots(1, 4, figsize=(24, 6))
    
    # 应用图片中的子图配置参数
    plt.subplots_adjust(
        left=0.04,      # 左边距
        bottom=0.099,   # 底边距
        right=0.957,    # 右边距
        top=0.78,       # 顶部边距
        wspace=0.407,    # 水平间距
        hspace=0.3      # 垂直间距
    )

    # 1. 整体决策边界图
    Z = classifier.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    # 使用imshow绘制决策区域
    im = axs[0].imshow(Z, extent=(xx.min(), xx.max(), yy.min(), yy.max()), origin='lower',
              cmap=plt.cm.colors.ListedColormap(class_colors), alpha=0.6)
    scatter = axs[0].scatter(X[:, 0], X[:, 1], c=y, edgecolors='k', marker='o', s=50, 
                   cmap=mcolors.ListedColormap(class_colors))
    axs[0].set_title('Overall Decision Boundaries\nMax Class Prediction', fontweight='bold', fontsize=12)
    axs[0].set_xlabel('Petal Length (cm)', fontsize=11)
    axs[0].set_ylabel('Petal Width (cm)', fontsize=11)
    

    # 2, 3, 4. 每一类的概率图
    for i, class_prob in enumerate(probs.transpose(2, 0, 1)):
        ax = axs[i + 1]
        
        # 对每个类别绘制概率图，并设置渐变色
        cmap = mcolors.LinearSegmentedColormap.from_list(
            f'class_{i}_colormap', ['white', class_colors[i]], N=256)
        contour = ax.contourf(xx, yy, class_prob, alpha=0.7, cmap=cmap, levels=20)
        
        # 画数据点
        ax.scatter(X[:, 0], X[:, 1], c=y, edgecolors='k', marker='o', s=50, 
                   cmap=mcolors.ListedColormap(class_colors), alpha=1)
        
        # 添加color bar
        cbar = fig.colorbar(contour, ax=ax, shrink=0.8)
        cbar.set_label('Probability', rotation=270, labelpad=15, fontsize=10)
        
        # 设置标题和标签，使用要求的数学符号
        ax.set_title(f'Class {i} Probability\n$p_{i} = f(x_2, x_3)$', fontweight='bold', fontsize=12)
        ax.set_xlabel('Petal Length (cm)', fontsize=11)
        ax.set_ylabel('Petal Width (cm)', fontsize=11)

    # 计算准确率
    train_score = classifier.score(X_train, y_train)
    test_score = classifier.score(X_test, y_test)
    
    # 设置总标题
    plt.suptitle(f'Classifier: {clf_name} | Train Accuracy: {train_score:.3f} | Test Accuracy: {test_score:.3f}', 
                 fontsize=14, fontweight='bold', y=0.94)
    
    plt.show()
    
    # 打印性能信息
    print(f"  训练准确率: {train_score:.3f}")
    print(f"  测试准确率: {test_score:.3f}")
    print("-" * 50)

# 最终性能比较表格
print("\n" + "="*70)
print("不同分类器性能比较总结")
print("="*70)
print(f"{'分类器':<20} | {'训练准确率':<10} | {'测试准确率':<10} | {'过拟合程度':<12}")
print("-" * 70)

for clf_name, classifier in classifiers.items():
    classifier.fit(X_train, y_train)
    train_score = classifier.score(X_train, y_train)
    test_score = classifier.score(X_test, y_test)
    overfit = train_score - test_score
    print(f"{clf_name:<20} | {train_score:<10.3f} | {test_score:<10.3f} | {overfit:<10.3f}")

print("=" * 70)