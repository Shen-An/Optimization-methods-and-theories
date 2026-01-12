function [theta_op,Cost,time]=LogicSR1(X,y)
%%这个函数用SR1算法估计逻辑回归参数
%%输入参数: X--解释变量的样本数据，每一列代表一个样本
%%         y--被解释变量的样本数据，为一维行向量，取0或1，与X中的数据一一对应
%%输出参数：theta_op--模型参数的估计值，Cost--代价函数f的值
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
r=1e-8;                      %%这个参数的设置可以修改
[n,N]=size(X);               %%算出样本数据的维数和样本的个数
X=[ones(1,N);X];             %%添加一行元素1放在矩阵X的最上面一行
y=y';                        %%将y转置成列向量
ep=1e-08;                    %%误差上界epsilon

theta=zeros(n+1,1);          %%初始化

grf=X*(sigm(X'*theta)-y);                   %%计算f的梯度向量
grfn=grf'*grf;                              %%计算梯度范数的平方
tic
%W=eye(n+1);                                 %%取初始矩阵为单位矩阵
%H=X*diag(sigm(X'*theta).*(1-sigm(X'*theta)))*X';      %%计算Hesse矩阵
%W=inv(H);
theta1=theta+0.01*grf;
s=theta1-theta;
grf1=X*(sigm(X'*theta1)-y);
eta=grf1-grf;
W=((eta'*s)/(eta'*eta))*eye(n+1);            %%这5行程序计算初始W 

while grfn>ep
    d=-W*grf;                                %%计算搜索方向
    alpha=LogicExactLS(theta,d,X,y);         %%调用精确线搜索函数LogicExactLS()
    theta1=theta+alpha*d;
    s=theta1-theta;
    grf1=X*(sigm(X'*theta1)-y);              %%计算f在点theta1的梯度向量
    eta=grf1-grf;
    e1=s-W*eta;
    a1=e1'*eta;
    a2=r*sqrt((e1'*e1)*(eta'*eta));
    if (abs(a1)>a2)
        W=W+(1/a1)*(e1*e1');                 %%更新W
    end
    theta=theta1;
    grf=grf1;
    grfn=grf'*grf;
    
end

time=toc;

theta_op=theta;

Cost=LogicLoss(theta,X,y);        %%计算代价函数的值

end

