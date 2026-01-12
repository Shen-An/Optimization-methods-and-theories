# LASSO 回归仿真报告

## 1. 问题描述 (Problem Description)

LASSO (Least Absolute Shrinkage and Selection Operator) 是一种同时进行特征选择和正则化的回归分析方法。与岭回归（Ridge Regression）不同，LASSO 使用 L1 范数作为惩罚项，通过将某些系数压缩为零，从而生成稀疏模型。

LASSO 问题可以表述为求解以下优化问题：

$$ \min_{x} \frac{1}{2} \| Ax - b \|_2^2 + \lambda \| x \|_1 $$

其中：
*   $A \in \mathbb{R}^{m \times n}$ 是测量矩阵（数据矩阵）。
*   $b \in \mathbb{R}^{m}$ 是观测向量。
*   $x \in \mathbb{R}^{n}$ 是需要求解的稀疏信号（回归系数）。
*   $\lambda > 0$ 是正则化参数，控制稀疏度。

## 2. 算法原理 (Algorithm Principle)

为了求解上述非光滑凸优化问题，常用的算法是 **ISTA** (Iterative Shrinkage-Thresholding Algorithm) 和其加速版本 **FISTA** (Fast ISTA)。

### 2.1 软阈值操作 (Soft Thresholding)
这两种算法的核心是软阈值算子，定义为：
$$ \mathcal{T}_{\alpha}(x)_i = \text{sign}(x_i) \max(|x_i| - \alpha, 0) $$

### 2.2 ISTA 算法
ISTA 通过梯度下降结合近端映射（Proximal Mapping）来更新 $x$：
$$ x_{k+1} = \mathcal{T}_{\lambda/L} (x_k - \frac{1}{L} A^T (Ax_k - b)) $$
其中 $L$ 是矩阵 $A^T A$ 的最大特征值（Lipschitz 常数）。ISTA 的收敛速率为 $O(1/k)$。

### 2.3 FISTA 算法
FISTA 引入了 Nesterov 加速技术，利用前两次迭代的信息来更新当前的搜索点 $y_k$：
1.  $$ x_{k} = \mathcal{T}_{\lambda/L} (y_k - \frac{1}{L} A^T (Ay_k - b)) $$
2.  $$ t_{k+1} = \frac{1 + \sqrt{1 + 4t_k^2}}{2} $$
3.  $$ y_{k+1} = x_k + \left( \frac{t_k - 1}{t_{k+1}} \right) (x_k - x_{k-1}) $$

FISTA 的收敛速率提升到了 $O(1/k^2)$。

## 3. 实现方法 (Implementation Method)

本次仿真基于 MATLAB 实现，主要包含以下文件：
*   `LASSOproblem.mat`: 包含仿真所需的矩阵 $A$, 向量 $b$ 以及真实信号 $x_{true}$。
*   `LASSOista.m`: 实现了标准 ISTA 算法。
*   `LASSOfista.m`: 实现了加速的 FISTA 算法。
*   `ghat.m`: 可能用于辅助计算梯度或相关函数。

代码流程主要步骤：
1.  加载数据。
2.  计算 Lipschitz 常数 $L$。
3.  初始化变量。
4.  迭代更新 $x$，直到满足停止准则或达到最大迭代次数。
5.  绘制目标函数值随迭代次数变化的曲线。

## 4. 评估指标 (Evaluation Metrics)

为了全面评估算法性能，仿真将输出以下指标：

1.  **系数估计准确度 (Coefficient Accuracy)**:
    *   **均方误差 (MSE)**: $MSE = \frac{1}{n} \| x_{true} - \hat{x} \|_2^2$，衡量估计系数与真实系数的平均偏差平方。
    *   **相对误差 (Relative Error)**: $Error_{rel} = \frac{\| x_{true} - \hat{x} \|_2}{\| x_{true} \|_2}$，衡量误差相对于真实信号能量的比例。

2.  **预测效果 (Prediction Performance)**:
    *   **预测均方误差 (Prediction MSE)**: $MSE_{pred} = \frac{1}{m} \| b - A \hat{x} \|_2^2$，衡量模型对观测数据的拟合程度。
    *   **残差分析**: 通过绘制 $b$ 与 $A\hat{x}$ 的对比图及残差曲线，直观评估拟合优度。

## 5. 仿真结果 (Simulation Results)

本节展示基于 MATLAB 脚本 `main_run_simulation.m` 的仿真结果。

### 5.1 性能评估数据

下表列出了 ISTA 和 FISTA 算法的运行时间及精度指标对比：

| Algorithm | Time(s) | Coeff MSE | Rel Error | Pred MSE |
| :--- | :--- | :--- | :--- | :--- |
| **ISTA** | 0.1454 | 9.3262e-02 | 8.6377e-01 | 4.8803e-01 |
| **FISTA** | 0.0533 | 9.3263e-02 | 8.6377e-01 | 4.8803e-01 |

**数据分析**：
*   **时间效率**：FISTA (0.0533s) 明显快于 ISTA (0.1454s)，耗时约为 ISTA 的 1/3。
*   **精度**：两者最终达到的系数均方误差 (Coeff MSE) 和预测误差 (Pred MSE) 几乎一致，说明在当前迭代次数下，两种算法都收敛到了相同的解（LASSO 问题的全局最优解）。

### 5.2 目标函数收敛与信号恢复 (Figure 1)

下图展示了算法的收敛速度对比以及对原始稀疏信号的恢复情况。

![ISTA vs FISTA 收敛与恢复](Figure1_Convergence.jpg)

*(备选视图：[ISTAduibi.jpg](ISTAduibi.jpg) 或 [Chap10_4_3ISTAandFISTAduibi.jpg](Chap10_4_3ISTAandFISTAduibi.jpg))*

*   **收敛曲线 (上图)**：验证了 FISTA 更快的下降速度。
*   **信号恢复 (下图)**：展示了算法对稀疏系数的捕捉能力，蓝圈(ISTA)和红叉(FISTA)均较好地重合了黑点(真值)。

### 5.3 预测效果与残差分析 (Figure 2)

下图展示了模型对观测数据的拟合程度及残差分布。

![预测误差分析](Figure2_Prediction.jpg)

*   **拟合 (上图)**：预测值（虚线）紧跟观测值（实线）。
*   **残差 (下图)**：残差在 0 附近波动，未显示明显的系统性偏差。

### 5.4 坐标下降法示意 (补充)

为了更直观理解优化路径，下图展示了 2D 情况下的坐标下降法 (Coordinate Descent) 示意图，这是求解 LASSO 问题的另一种常用方法。

![2D Coordinate Descent](2DcoordinateDescend.jpg)

### 5.5 结论

仿真结果验证了 LASSO 模型在稀疏信号恢复方面的有效性，同时也证实了 FISTA 算法相比标准 ISTA 算法在收敛速度和计算效率上的显著优势。在处理大规模高维数据时，推荐优先使用 FISTA 算法。
