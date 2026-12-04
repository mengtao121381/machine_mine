"""
机器学习练习1：线性回归
- 手动实现梯度下降法求解线性回归
- 与 sklearn 官方实现做结果对比
"""
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt

# 解决中文显示问题（Windows生效，Mac可替换为 ['Arial Unicode MS']）
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ---------------------- 1. 构造测试数据 ----------------------
np.random.seed(42)  # 固定随机种子，结果可复现
x = np.random.rand(100, 1) * 10       # 特征：0~10的100个随机数
y = 2.5 * x + 1.2 + np.random.randn(100, 1) * 1.5  # 真实关系 y=2.5x+1.2，加噪声

# ---------------------- 2. 手动实现梯度下降线性回归 ----------------------
class MyLinearRegression:
    def __init__(self, learning_rate=0.01, n_iterations=1000):
        self.learning_rate = learning_rate  # 学习率
        self.n_iterations = n_iterations    # 迭代次数
        self.weights = None  # 斜率（权重）
        self.bias = None     # 截距

    def fit(self, X, y):
        n_samples, n_features = X.shape
        # 初始化参数
        self.weights = np.zeros((n_features, 1))
        self.bias = 0

        # 梯度下降迭代
        for _ in range(self.n_iterations):
            y_pred = np.dot(X, self.weights) + self.bias          # 预测值
            dw = (1 / n_samples) * np.dot(X.T, (y_pred - y))      # 权重梯度
            db = (1 / n_samples) * np.sum(y_pred - y)             # 截距梯度
            self.weights -= self.learning_rate * dw               # 更新权重
            self.bias -= self.learning_rate * db                  # 更新截距

    def predict(self, X):
        return np.dot(X, self.weights) + self.bias

# ---------------------- 3. 训练手写模型 ----------------------
my_model = MyLinearRegression(learning_rate=0.01, n_iterations=1000)
my_model.fit(x, y)
y_pred_my = my_model.predict(x)
mse_my = mean_squared_error(y, y_pred_my)

print("=== 手动实现线性回归结果 ===")
print(f"斜率: {my_model.weights[0][0]:.4f}")
print(f"截距: {my_model.bias:.4f}")
print(f"均方误差MSE: {mse_my:.4f}")

# ---------------------- 4. sklearn调包对比 ----------------------
sk_model = LinearRegression()
sk_model.fit(x, y)
y_pred_sk = sk_model.predict(x)
mse_sk = mean_squared_error(y, y_pred_sk)

print("\n=== sklearn 官方结果 ===")
print(f"斜率: {sk_model.coef_[0][0]:.4f}")
print(f"截距: {sk_model.intercept_[0]:.4f}")
print(f"均方误差MSE: {mse_sk:.4f}")

# ---------------------- 5. 可视化结果 ----------------------
plt.scatter(x, y, label='原始数据', alpha=0.6)
plt.plot(x, y_pred_my, color='red', linewidth=2, label='手动实现')
plt.plot(x, y_pred_sk, color='green', linestyle='--', linewidth=2, label='sklearn')
plt.xlabel('特征 x')
plt.ylabel('标签 y')
plt.legend()
plt.title('线性回归结果对比')
plt.savefig('01_linear_regression_plot.png', dpi=100)
print("\n结果图已保存为 01_linear_regression_plot.png")
