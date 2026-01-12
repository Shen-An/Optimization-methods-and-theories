function [theta_op,Cost,time]=modifyEigenNeewtonLogic(X,y)
%%这个函数用修改谱分解牛顿法估计逻辑回归参数
%%输入参数: X--解释变量的样本数据，每一列代表一个样本
%%         y--被解释变量的样本数据，为一维行向量，取0或1，与X中的数据一一对应
%%输出参数：theta_op--模型参数的估计值，Cost--代价函数f的值
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
beta=0.000001;                    %%这个参数的设置可以修改
[n,N]=size(X);               %%算出样本数据的维数和样本的个数
X=[ones(1,N);X];             %%添加一行元素1放在矩阵X的最上面一行
y=y';                        %%将y转置成列向量
ep=1e-08;                    %%误差上界epsilon

theta=zeros(n+1,1);          %%初始化

grf=X*(sigm(X'*theta)-y);    %%计算f的梯度向量
grfn=grf'*grf;               %%计算梯度范数的平方
  

tic
while grfn>ep
    H=X*diag(sigm(X'*theta).*(1-sigm(X'*theta)))*X';      %%计算Hesse矩阵
    [U,D]=eig(H);                                         %%计算H的谱分解
    lambda1=max(diag(D));                                 %%最大特征值
    lambdan=min(diag(D));                                 %%最小特征值
    if lambdan>beta*(lambda1-lambdan)
        vN=-U*inv(D)*U'*grf;
        theta=theta+vN; 
    else
        c=abs(lambdan)+beta*(lambda1-lambdan);
        d=-U*inv(D+c*eye(n+1))*U'*grf;                 %%d只是牛顿步的近似代替
        alpha=LogicExactLS(theta,d,X,y);             %%调用精确线搜索函数LogicExactLS()
        theta=theta+alpha*d;                         %%更新theta
    end

    grf=X*(sigm(X'*theta)-y);         %%计算f在当前点的梯度向量
    grfn=grf'*grf;                   %%计算当前梯度范数的平方
    
end
time=toc;

theta_op=theta;

Cost=LogicLoss(theta,X,y);        %%计算损失函数的值

end
