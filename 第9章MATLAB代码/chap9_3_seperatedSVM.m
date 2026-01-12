function [lambda,w,b]=chap9_3_seperatedSVM(X,y)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%这个函数利用9.3.2节的算法Algorithm 47求解训练样本线性可分的支撑向量机模型(9.85)—(9.86)
%%输入参数:X--样本特征矩阵，每一列代表一个样本的特征
%%        y--类别标签， 与X对应
%%输出参数：lambda--对偶最优解
%%         w,b--最佳分离超平面的法向量和常数项
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
N=size(X,2);


lambda=10*ones(N,1);                     %%初始点
t=0.0005;
mu=2;
ep=1e-12;
numIter=30;                   %%迭代次数
s=1/t;
nu=0;
alpha=0.01;
beta=0.5;

G=zeros(N,N);
for i=1:N
    for j=1:N
        G(i,j)=y(i)*y(j)*X(:,i)'*X(:,j);
    end
end
grft=G*lambda-ones(N,1)-s*(1./lambda);      %%计算梯度向量
Hessft=G+s*diag(1./lambda.^2);              %%计算Hesse矩阵
r=[grft+y'*nu;y*lambda];             %%计算残差向量r(lambda,nu)
rn=r'*r;                             %%计算残差向量r的范数的平方
for j=1:numIter
    while rn>ep
        K=[Hessft,y';y,0];
        dw=-K\r;                 %%计算主-对偶牛顿步
        dlambda=dw(1:N);
        dnu=dw(N+1);
        t=1;
        lambda1=lambda+t*dlambda;
        nu1=nu+t*dnu;
        grft1=G*lambda1-ones(N,1)-s*(1./lambda1);
        r1=[grft1+y'*nu1;y*lambda1];
        r1n=r1'*r1;
        while r1n>(1-alpha*t)^2*rn   %%回溯线搜索，见算法Algorithm 43
            t=beta*t;
            lambda1=lambda+t*dlambda;
            nu1=nu+t*dnu;
            grft1=G*lambda1-ones(N,1)-s*(1./lambda1);
            r1=[grft1+y'*nu1;y*lambda1];
            r1n=r1'*r1;
        end
        lambda=lambda1;     %%更新变量lambda
        nu=nu1;             %%更新变量nu
        Hessft=G+s*diag(1./lambda.^2);    %%重新计算Hesse矩阵
        r=r1;
        rn=r1n;
    end
    s=s/mu;
    grft=G*lambda-ones(N,1)-s*(1./lambda); 
    Hessft=G+s*diag(1./lambda.^2);
    r=[grft+y'*nu;y*lambda];
    rn=r'*r;
end
S=find(lambda>0.00001);        %%找支撑向量（的索引）
w=X(:,S)*(lambda(S).*y(S)');   
nS=size(S,1);
b=(1/nS)*sum(y(S)-w'*X(:,S));
end




