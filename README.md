# 最优化理论与算法课程仿真代码库

本仓库包含最优化课程的 MATLAB 仿真代码，涵盖了从基础梯度下降到现代稀疏优化（LASSO、L1趋势过滤）等多个主题。代码按章节组织，每个章节演示了特定的优化算法及其在实际问题中的应用。

## 目录结构

*   `cvx/` - 凸优化工具箱应用示例 (L1 趋势过滤)
*   `第6章MATLAB代码/` - 无约束优化与逻辑回归
*   `第7章MATLAB代码/` - 正交距离回归 (ODR) 与最小二乘
*   `第9章MATLAB代码/` - 支持向量机 (SVM)
*   `第10章MATLAB代码/` - 稀疏优化 (LASSO, ISTA/FISTA)

---

## 详细说明

### 1. CVX 凸优化应用
**主要脚本**: `run_l1_trend_filtering_nasdaq.m`

该脚本演示了基于 **L1 趋势过滤 (L1 Trend Filtering)** 的金融时间序列分析。
*   **功能**:
    *   自动配置 CVX 环境。
    *   加载 `nasdaq100.txt` 数据或生成几何布朗运动 (GBM) 模拟数据。
    *   构建并求解凸优化问题：$\min \frac{1}{2}\|y-x\|_2^2 + \lambda \|Dx\|_1$。
    *   循环测试不同的正则化参数 $\lambda$。
*   **可视化**: 绘制原始对数价格与提取的趋势线，并保存为 `Nasdaq_L1_Trend_Lambda_*.png`。

### 2. 第6章：无约束梯度优化 (逻辑回归)
**主要脚本**: `run_simulation.m`

该章节重点比较了不同梯度类算法在**逻辑回归 (Logistic Regression)** 任务上的表现。
*   **算法对比**:
    1.  **固定步长梯度下降**: 传统的梯度下降。
    2.  **精确线搜索梯度下降 (Exact Line Search)**: 每一步寻找最优步长。
    3.  **共轭梯度法 (Conjugate Gradient)**: 利用共轭方向加速收敛。
*   **输出**:
    *   **Loss收敛曲线**: `Loss_Convergence.png`，展示不同算法随迭代次数下降的速度。
    *   **决策边界**: `Classification_Boundary.png`，2D/3D 空间中的分类超平面可视化。
    *   控制台输出最终的逻辑回归模型参数方程。

### 3. 第7章：正交距离回归 (ODR)
**主要脚本**: `run_ODR_simulation.m`

该脚本探讨了当自变量 $x$ 也存在误差时的回归问题，对比了 **OLS** 与 **ODR**。
*   **核心内容**:
    *   **最小二乘法 (OLS)**: 仅最小化 $y$ 方向误差（假设 $x$ 精确）。
    *   **正交距离回归 (ODR)**: 同时最小化 $x$ 和 $y$ 方向的误差距离（Total Least Squares 的推广）。
*   **功能**:
    *   针对二次多项式模型 $y = \beta_0 + \beta_1 x + \beta_2 x^2$ 进行拟合。
    *   使用拟牛顿法求解 ODR 的非线性最小二乘问题。
*   **可视化**: 绘制数据点、OLS 拟合曲线、ODR 拟合曲线及 ODR 的正交误差连线。

### 4. 第9章：支持向量机 (SVM)
**主要脚本**: `SVM_Simulation_Script.m`

该脚本实现了 SVM 的原始对偶问题求解，覆盖硬间隔与软间隔两种场景。
*   **场景**:
    1.  **线性可分 (Hard Margin)**: 数据完全可分，求解最大间隔超平面。
    2.  **线性不可分 (Soft Margin)**: 数据存在重叠，引入松弛变量和惩罚系数 $C$。
*   **功能**:
    *   生成 3D 模拟数据集。
    *   求解 SVM 对偶问题的二次规划 (QP)。
    *   可视化 **超平面**、**间隔边界** 以及 **支撑向量 (Support Vectors)**。
    *   演示不同惩罚系数 $C$ 对决策边界的影响。

### 5. 第10章：稀疏优化 (LASSO)
**主要脚本**: `main_run_simulation.m`

该章节实现了解决 LASSO 问题 ($\min \frac{1}{2}\|Ax-b\|_2^2 + \lambda \|x\|_1$) 的一阶临近梯度算法。
*   **算法实现**:
    *   **ISTA** (Iterative Shrinkage-Thresholding Algorithm): 迭代收缩阈值算法。
    *   **FISTA** (Fast ISTA): 引入 Nesterov 加速技术的快速版本。
*   **性能评估**:
    *   对比 ISTA 与 FISTA 的收敛速度（目标函数值 vs 迭代次数）。
    *   计算系数恢复误差 (MSE) 和预测误差。
*   **输出**:
    *   `Figure1_Convergence.jpg`: 算法收敛速度对比图。
    *   `Figure2_Prediction.jpg`: 信号原始值与预测值的对比。

---

## 快速开始

1.  打开 MATLAB 并将工作路径设置为本文件夹根目录。
2.  若要运行 CVX 相关代码，请确保已安装 CVX 工具箱并运行过 `cvx_setup`。
3.  直接运行上述任意章节的 `main` 脚本即可复现仿真结果和图表。
