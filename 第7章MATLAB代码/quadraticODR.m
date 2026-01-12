function [beta,delta,J]=quadraticODR(x,y)
%%这个函数的功能是实现二次正交距离回归，参见教材7.3.3节
%%输入参数: x,y---样本数据
%%输出参数: beta---二次多项式的系数, delta---自变量的摄动量
%%          J---目标函数的最小值
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
N=size(x,2);
theta=zeros(N+3,1);
theta(1:3)=quadraticLSestmator(x,y);   %%最小二乘法求theta的初值
gradJ=quadraticODRgrad(theta,x,y);     %%求J的梯度
gradJn=gradJ'*gradJ;                   %%J的梯度的范数平方


theta1=theta+0.01*gradJ;
s=theta1-theta;
gradJ1=quadraticODRgrad(theta1,x,y);
eta=gradJ1-gradJ;
W=((eta'*s)/(eta'*eta))*eye(N+3);       %%以上5行程序计算初始W

ep=1e-12;
while gradJn>ep
    d=-W*gradJ;                                %%计算搜索方向
    alpha=quadODRExactLS(theta,d,x,y);         %%精确线搜索确定步长
    theta1=theta+alpha*d;
    s=theta1-theta;
    gradJ1=quadraticODRgrad(theta1,x,y);              %%计算f在点theta1的梯度向量
    eta=gradJ1-gradJ;
    a1=eta'*s;
    A1=W*eta*s';
    W=W-(1/a1)*(A1+A1')+((1+(eta'*W*eta)/a1)/a1)*(s*s');
    theta=theta1;
    gradJ=gradJ1;
    gradJn=gradJ'*gradJ;

    
end

beta=theta(1:3);
delta=theta(4:N+3);
e=beta(1)+beta(2)*(x+delta')+beta(3)*(x+delta').^2-y;
J=e*e'/2+delta'*delta/2;
end



