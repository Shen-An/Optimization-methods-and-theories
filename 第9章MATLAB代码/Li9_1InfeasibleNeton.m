function [x_op,nu_op,f_op]=Li9_1InfeasibleNeton(A,b)
%%这个函数的功能是用初始点不是可行点的算法Algorithm 44计算例9.1中的优化问题
%%输入参数：A,b--定义等式约束条件的矩阵和向量，见例9.1
%%输出参数：x_op--最优点，nu--对偶最优点，f_op最优值
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
[m,n]=size(A);
x=ones(n,1);
nu=zeros(m,1);
alpha=0.01;
beta=0.5;
ep=1e-12;
grf=-1./x;                  %%计算f的梯度
Hessf=diag(1./(x.*x));      %%计算f的Hesse矩阵
r=[grf+A'*nu;A*x-b];        %%计算残差向量r(x,nu)
rn=r'*r;                    %%残差范数的平方
while rn>ep
    K=[Hessf,A';A,zeros(m,m)];
    dy=-K\r;
    dx=dy(1:n);
    dnu=dy(n+1:n+m);
    t=1;
    x1=x+t*dx;
    nu1=nu+t*dnu;
    grf1=-1./x1;
    r1=[grf1+A'*nu1;A*x1-b];
    r1n=r1'*r1;
    while r1n>(1-alpha*t)^2*rn   %%回溯线搜索，见算法Algorithm 43
        t=beta*t;
        x1=x+t*dx;
        nu1=nu+t*dnu;
        grf1=-1./x1;
        r1=[grf1+A'*nu1;A*x1-b];
        r1n=r1'*r1;
    end
    x=x1;
    nu=nu1;
    Hessf=diag(1./(x.*x));
    r=r1;
    rn=r1n;
end
x_op=x;
nu_op=nu;
f_op=-sum(log(x));
end







