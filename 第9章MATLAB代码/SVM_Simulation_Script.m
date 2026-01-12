% SVM_Simulation_Script.m
% 这是一个演示脚本，用于运行并可视化SVM仿真结果。
% 它调用了 chap9_3_seperatedSVM.m (线性可分) 和 chap9_3_nonseparatedSVM.m (线性不可分)

clear; clc; close all;

% 添加包含函数的子文件夹到路径
% 假设脚本位于 d:\CHD\master\研一课程\上\最优化\第9章MATLAB代码\
% 而函数位于 d:\CHD\master\研一课程\上\最优化\第9章MATLAB代码\第9章MATLAB代码\
% if exist('第9章MATLAB代码', 'dir')
%     addpath('第9章MATLAB代码');
% end

%% 第一部分：线性可分情况 (Hard Margin SVM)
fprintf('==============================================\n');
fprintf('正在运行线性可分 SVM 仿真 (Hard Margin)...\n');

% 1. 生成线性可分数据
rng(10); % 设定随机数种子以保证结果可复现
N1 = 20;
N2 = 20;
% 类 +1：中心在 [1.5; 1.5; 1.5]，标准差 0.4
X1 = [1.5; 1.5; 1.5] + 0.4 * randn(3, N1);
y1 = ones(N1, 1);
% 类 -1：中心在 [3.5; 0; 0]，标准差 0.4
X2 = [3.5; 0; 0] + 0.4 * randn(3, N2);
y2 = -ones(N2, 1);

X_sep = [X1, X2];
y_sep = [y1; y2]'; % 转置为行向量，适配算法函数的要求

% 2. 调用算法 chap9_3_seperatedSVM
fprintf('调用 chap9_3_seperatedSVM 求解...\n');
[lambda_sep, w_sep, b_sep] = chap9_3_seperatedSVM(X_sep, y_sep);

fprintf('求解完成。\nw = [%f; %f; %f]\nb = %f\n', w_sep(1), w_sep(2), w_sep(3), b_sep);

% 3. 可视化
figure('Name', '线性可分 SVM 仿真结果 (3D)', 'NumberTitle', 'off', 'Color', 'w');
hold on; grid on; box on; view(3); rotate3d on;
title('线性可分 SVM (Hard Margin) - 3D');

% 绘制样本点
h1 = plot3(X1(1, :), X1(2, :), X1(3, :), 'ro', 'MarkerFaceColor', 'r', 'DisplayName', 'Class +1');
h2 = plot3(X2(1, :), X2(2, :), X2(3, :), 'bs', 'MarkerFaceColor', 'b', 'DisplayName', 'Class -1');

% 绘制分离超平面 w'x + b = 0  =>  x3 = (-w1*x1 - w2*x2 - b) / w3
x_range = [min(X_sep(1,:)) - 0.5, max(X_sep(1,:)) + 0.5];
y_range = [min(X_sep(2,:)) - 0.5, max(X_sep(2,:)) + 0.5];
[X_mesh, Y_mesh] = meshgrid(linspace(x_range(1), x_range(2), 20), linspace(y_range(1), y_range(2), 20));

if abs(w_sep(3)) > 1e-4
    Z_hyperplane = -(w_sep(1) * X_mesh + w_sep(2) * Y_mesh + b_sep) / w_sep(3);
    h3 = surf(X_mesh, Y_mesh, Z_hyperplane, 'FaceColor', 'k', 'FaceAlpha', 0.3, 'EdgeColor', 'none', 'DisplayName', 'Hyperplane');
    
    % 绘制间隔边界 w'x + b = 1 和 w'x + b = -1
    Z_margin_pos = -(w_sep(1) * X_mesh + w_sep(2) * Y_mesh + b_sep - 1) / w_sep(3);
    Z_margin_neg = -(w_sep(1) * X_mesh + w_sep(2) * Y_mesh + b_sep + 1) / w_sep(3);
    
    mesh(X_mesh, Y_mesh, Z_margin_pos, 'EdgeColor', 'k', 'LineStyle', '--', 'FaceColor', 'none', 'DisplayName', 'Margin');
    mesh(X_mesh, Y_mesh, Z_margin_neg, 'EdgeColor', 'k', 'LineStyle', '--', 'FaceColor', 'none');
else
    title('垂直于 X-Y 平面的超平面，无法绘制 Z 函数');
end

% 标记支撑向量 (lambda > 0)
sv_indices = find(lambda_sep > 1e-4);
h5 = plot3(X_sep(1, sv_indices), X_sep(2, sv_indices), X_sep(3, sv_indices), 'ko', 'MarkerSize', 12, 'LineWidth', 1.5, 'DisplayName', 'Support Vectors');

xlabel('特征 x_1'); ylabel('特征 x_2'); zlabel('特征 x_3');
legend([h1, h2], 'Location', 'best'); % 3D图例可能遮挡，仅显示数据图例
axis equal;
hold off;

%% 第二部分：线性不可分情况 (Soft Margin SVM)
fprintf('\n==============================================\n');
fprintf('正在运行线性不可分 SVM 仿真 (Soft Margin)...\n');

% 1. 生成线性不可分数据 (重叠)
rng(5); 
N1 = 30;
N2 = 30;
% 类 +1：中心在 [2; 2; 2]
X1 = [2; 2; 2] + 0.6 * randn(3, N1);
y1 = ones(N1, 1);
% 类 -1：中心在 [3; 1; 1]
X2 = [3; 1; 1] + 0.6 * randn(3, N2);
y2 = -ones(N2, 1);

X_nonsep = [X1, X2];
y_nonsep = [y1; y2]'; % 转置为行向量，适配算法函数的要求

% 定义不同的惩罚参数 C
C_values = [1, 10, 100];

for k = 1:length(C_values)
    C_val = C_values(k);
    
    % 2. 调用算法 chap9_3_nonseparatedSVM
    fprintf('调用 chap9_3_nonseparatedSVM 求解 (C=%d)...\n', C_val);
    [lambda_non, w_non, b_non] = chap9_3_nonseparatedSVM(X_nonsep, y_nonsep, C_val);

    fprintf('求解完成。\nw = [%f; %f; %f]\nb = %f\n', w_non(1), w_non(2), w_non(3), b_non);

    % 3. 可视化
    figure_title = sprintf('线性不可分 SVM (Soft Margin) - 3D, C=%d', C_val);
    figure('Name', figure_title, 'NumberTitle', 'off', 'Color', 'w');
    hold on; grid on; box on; view(3); rotate3d on;
    title(figure_title);

    % 绘制样本点
    h1 = plot3(X1(1, :), X1(2, :), X1(3, :), 'ro', 'MarkerFaceColor', 'r', 'DisplayName', 'Class +1');
    h2 = plot3(X2(1, :), X2(2, :), X2(3, :), 'bs', 'MarkerFaceColor', 'b', 'DisplayName', 'Class -1');

    % 绘制分离超平面
    x_range = [min(X_nonsep(1,:)) - 0.5, max(X_nonsep(1,:)) + 0.5];
    y_range = [min(X_nonsep(2,:)) - 0.5, max(X_nonsep(2,:)) + 0.5];
    [X_mesh, Y_mesh] = meshgrid(linspace(x_range(1), x_range(2), 20), linspace(y_range(1), y_range(2), 20));

    if abs(w_non(3)) > 1e-4
        Z_hyperplane = -(w_non(1) * X_mesh + w_non(2) * Y_mesh + b_non) / w_non(3);
        h3 = surf(X_mesh, Y_mesh, Z_hyperplane, 'FaceColor', 'k', 'FaceAlpha', 0.3, 'EdgeColor', 'none', 'DisplayName', 'Hyperplane');
        
        % 绘制间隔边界
        Z_margin_pos = -(w_non(1) * X_mesh + w_non(2) * Y_mesh + b_non - 1) / w_non(3);
        Z_margin_neg = -(w_non(1) * X_mesh + w_non(2) * Y_mesh + b_non + 1) / w_non(3);
        
        mesh(X_mesh, Y_mesh, Z_margin_pos, 'EdgeColor', 'k', 'LineStyle', '--', 'FaceColor', 'none', 'DisplayName', 'Margin');
        mesh(X_mesh, Y_mesh, Z_margin_neg, 'EdgeColor', 'k', 'LineStyle', '--', 'FaceColor', 'none');
    else
        title(sprintf('C=%d: 垂直于 X-Y 平面的超平面，无法绘制 Z 函数', C_val));
    end

    % 标记支撑向量
    sv_indices = find(lambda_non > 1e-4);
    h5 = plot3(X_nonsep(1, sv_indices), X_nonsep(2, sv_indices), X_nonsep(3, sv_indices), 'ko', 'MarkerSize', 12, 'LineWidth', 1.5, 'DisplayName', 'Support Vectors');

    xlabel('特征 x_1'); ylabel('特征 x_2'); zlabel('特征 x_3');
    legend([h1, h2], 'Location', 'best');
    axis equal;
    hold off;
end

fprintf('\n仿真结束。请查看生成的图形窗口。\n');