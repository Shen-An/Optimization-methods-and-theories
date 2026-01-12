% run_l1_trend_filtering.m
% 这是一个封装脚本，用于自动初始化 CVX 环境并运行 l1 趋势过滤仿真

%% 1. 环境初始化 (自动运行 cvx_setup/cvx_startup)
% 获取当前脚本所在目录的上级目录（假设 cvx_setup.m 在 cvx 根目录）
% 根据您的路径结构：...\cvx\examples\time_series_analysis\
% 我们需要向上回溯找到 cvx 根目录
current_path = fileparts(mfilename('fullpath'));
% 尝试向上寻找包含 cvx_setup.m 的目录
cvx_root = '';
temp_path = current_path;
for i = 1:5 % 最多向上查找5层
    if exist(fullfile(temp_path, 'cvx_setup.m'), 'file')
        cvx_root = temp_path;
        break;
    end
    temp_path = fileparts(temp_path);
end

if isempty(cvx_root)
    warning('未自动找到 CVX 根目录。请确保您已手动运行 cvx_setup 或将 CVX 添加到路径。');
else
    disp(['发现 CVX 根目录: ' cvx_root]);
    
    % 检测是否需要运行 cvx_setup
    % 如果路径发生变化（如从 Desktop 移动到这里），必须运行 cvx_setup 更新路径
    disp('正在配置 CVX (运行 cvx_setup 以修复潜在的路径问题)...');
    try
        % 强制运行 cvx_setup 而不仅仅是 cvx_startup，以确保求解器路径被正确更新
        current_dir = pwd;
        cd(cvx_root);
        cvx_setup;
        cd(current_dir);
    catch ME
        warning('运行 cvx_setup 失败。错误: %s', ME.message);
    end
end

%% 2. L1 趋势过滤仿真代码
disp('开始运行 L1 趋势过滤仿真...');

% --- 算法实现部分 ---

% (1) 加载数据
% 尝试读取 snp500.txt，如果不存在则生成模拟数据
data_file = 'snp500.txt';
if exist(data_file, 'file')
    y = csvread(data_file);
    disp('已加载 S&P 500 数据。');
else
    % 为了兼容在 examples/time_series_analysis 目录下运行的情况，尝试查找该目录下的数据
    possible_data_path = fullfile(current_path, 'examples', 'time_series_analysis', 'snp500.txt');
    if exist(possible_data_path, 'file')
        y = csvread(possible_data_path);
         disp('已加载 S&P 500 数据。');
    else
        disp('未找到 snp500.txt，生成模拟正弦波数据...');
        rng(1); % 固定随机种子
        n_sim = 200;
        t = (1:n_sim)';
        y = 2*sin(t/15) + sin(t/5) + 0.3*randn(n_sim,1); % 合成带噪声信号
    end
end

n = length(y);

% (2) 构造二阶差分矩阵 D
% D * x ≈ 0 意味着 x 是线性的
e = ones(n,1);
D = spdiags([e -2*e e], 0:2, n-2, n);

% (3) 设置正则化参数 Lambda
lambda = 1; 

% (4) 使用 CVX 求解凸优化问题
% minimize 0.5 * ||y - x||_2^2 + lambda * ||D * x||_1
try
    cvx_begin
        variable x(n)
        minimize( 0.5*sum_square(y-x) + lambda*norm(D*x,1) )
    cvx_end
catch ME
    error('CVX 求解出错。请检查 CVX 是否已正确安装和许可。\n错误信息: %s', ME.message);
end

%% 3. 结果可视化
figure('Name', 'L1 Trend Filtering Simulation', 'NumberTitle', 'off');
plot(1:n, y, 'k:', 'LineWidth', 1.0, 'DisplayName', '原始噪声数据'); hold on;
plot(1:n, x, 'b-', 'LineWidth', 2.0, 'DisplayName', 'L1 趋势估计 (分段线性)'); hold off;
xlabel('时间'); 
ylabel('数值');
title(['L1 趋势过滤 (Lambda = ' num2str(lambda) ')']);
legend show;
grid on;

% --- 图像保存核心代码 ---
% 1. 定义保存参数：文件名（包含lambda值，避免重复覆盖）、保存格式、保存路径
save_filename = ['L1_Trend_Filtering_Lambda_' num2str(lambda) '.png']; % 带参数的文件名
save_path = fullfile(pwd, save_filename); % 保存到当前工作目录（可修改为自定义路径）

% 2. 选择保存函数（推荐两种常用方式，按需选择）
% % 方式1：imwrite + getframe（捕获当前图窗，保存为位图格式，兼容性好）
% frame = getframe(gcf); % 获取当前图窗内容
% img = frame2im(frame); % 转换为图像矩阵
% imwrite(img, save_path); % 保存为PNG格式（可改为jpg、tif等）

% 方式2：print 函数（更适合高质量矢量图/位图保存，支持分辨率设置，推荐学术绘图）
print(gcf, save_path, '-dpng', '-r300'); % -dpng指定格式，-r300指定分辨率300DPI（高清）

% 3. 打印保存成功提示
disp(['图像已成功保存至：' save_path]);
disp('仿真完成。');