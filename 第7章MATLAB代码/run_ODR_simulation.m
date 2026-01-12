% run_ODR_simulation.m
% 正交距离回归 (ODR) 仿真运行脚本
% 此脚本加载数据，分别执行最小二乘法 (OLS) 和正交距离回归 (ODR)。
% 并对比两者的拟合效果及残差。

clear; clc; close all;

%% 1. 加载数据
% 数据包含变量 x 和 y
if exist('quadraticODRdata.mat', 'file')
    load('quadraticODRdata.mat');
else
    error('未找到数据文件 quadraticODRdata.mat');
end

% 确保 x 和 y 是行向量
if iscolumn(x), x = x'; end
if iscolumn(y), y = y'; end

fprintf('数据加载完成。样本均值数量: %d\n', length(x));

%% 2. 最小二乘法 (OLS) 估计
% OLS 仅通过最小化 y 方向的误差来估计参数
fprintf('正在执行最小二乘法 (OLS)...\n');
beta_ols = quadraticLSestmator(x, y);

% 构建 OLS 公式字符串
ols_eqn_str = sprintf('y = %.4f %+.4fx %+.4fx^2', beta_ols(1), beta_ols(2), beta_ols(3));
fprintf('OLS 拟合公式: %s\n', ols_eqn_str);

fprintf('OLS 拟合参数 (beta):\n');
fprintf('  beta_0 (常数项): %.4f\n', beta_ols(1));
fprintf('  beta_1 (一次项): %.4f\n', beta_ols(2));
fprintf('  beta_2 (二次项): %.4f\n', beta_ols(3));

%% 3. 正交距离回归 (ODR) 估计
% ODR 同时最小化 x 和 y 方向的误差
% 使用拟牛顿法 (Quasi-Newton) 求解
fprintf('\n正在执行正交距离回归 (ODR)...\n');
[beta_odr, delta_odr, J_odr] = quadraticODR(x, y);

% 构建 ODR 公式字符串
odr_eqn_str = sprintf('y = %.4f %+.4fx %+.4fx^2', beta_odr(1), beta_odr(2), beta_odr(3));
fprintf('ODR 拟合公式: %s\n', odr_eqn_str);

fprintf('ODR 拟合参数 (beta):\n');
fprintf('  beta_0 (常数项): %.4f\n', beta_odr(1));
fprintf('  beta_1 (一次项): %.4f\n', beta_odr(2));
fprintf('  beta_2 (二次项): %.4f\n', beta_odr(3));
fprintf('ODR 最终目标函数值 (Costs): %.6f\n', J_odr);

%% 4. 结果可视化
figure('Name', 'ODR vs OLS Simulation', 'Color', 'w');
hold on; grid on; box on;

% 4.1 绘制原始数据点
h_data = plot(x, y, 'ko', 'MarkerFaceColor', 'k', 'DisplayName', '原始数据 (Observed Data)');

% 4.2 准备绘图用的平滑 x 轴数据
x_plot = linspace(min(x)-1, max(x)+1, 200);

% 4.3 绘制 OLS 拟合曲线
y_plot_ols = beta_ols(1) + beta_ols(2)*x_plot + beta_ols(3)*x_plot.^2;
h_ols = plot(x_plot, y_plot_ols, 'r--', 'LineWidth', 2, 'DisplayName', ['OLS: ' ols_eqn_str]);

% 4.4 绘制 ODR 拟合曲线
y_plot_odr = beta_odr(1) + beta_odr(2)*x_plot + beta_odr(3)*x_plot.^2;
h_odr = plot(x_plot, y_plot_odr, 'b-', 'LineWidth', 2, 'DisplayName', ['ODR: ' odr_eqn_str]);

% 4.5 可视化 ODR 的正交误差线
% ODR 认为真实点并不是观测到的 x，而是 x + delta
x_true_est = x + delta_odr'; 
y_true_est = beta_odr(1) + beta_odr(2)*x_true_est + beta_odr(3)*x_true_est.^2;

% 画线连接观测点和估计的真实点
for i = 1:length(x)
    line([x(i), x_true_est(i)], [y(i), y_true_est(i)], 'Color', [0.5 0.5 1], 'LineStyle', '-', 'LineWidth', 1);
end
% 仅为了图例添加一个假对象
h_err = plot(NaN, NaN, 'Color', [0.5 0.5 1], 'LineStyle', '-', 'LineWidth', 1, 'DisplayName', 'ODR 误差 (Residuals)');

% 设置图形属性
title('二次多项式拟合对比: OLS vs ODR');
xlabel('自变量 x');
ylabel('因变量 y');
legend([h_data, h_ols, h_odr, h_err], 'Location', 'best');

fprintf('\n仿真结束，结果已绘制。\n');
