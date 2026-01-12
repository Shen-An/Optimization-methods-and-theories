function [lambda,w,b]=chap9_3_nonseparatedSVM(X,y,c)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%这个函数利用9.3.2节的算法Algorithm 48求解训练样本不是线性可分的支撑向量机模型(9.94)—(9.96)
%%输入参数:X--样本特征矩阵，每一列代表一个样本的特征
%%        y--类别标签， 与X对应
%%        c--惩罚参数 (可选，默认为10)
%%输出参数：lambda--对偶最优解
%%         w,b--最佳分离超平面的法向量和常数项
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
N=size(X,2);
if nargin < 3
    c = 10;
end
lambda=(c/2)*ones(N,1);                     %%初始点
t=0.002;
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

grft=G*lambda-ones(N,1)-s*(1./lambda-1./(c-lambda));    %%计算梯度向量
Hessft=G+s*diag(1./lambda.^2+1./(c-lambda).^2);        %%计算Hesse矩阵
r=[grft+y'*nu;y*lambda];                     %%计算残差向量r(lambda,nu)
rn=r'*r;                                     %%计算残差向量r的范数的平方

for j=1:numIter
    while rn>ep
        K=[Hessft,y';y,0];
        dw=-K\r;                 %%计算主-对偶牛顿步
        dlambda=dw(1:N);
        dnu=dw(N+1);
        t=1;
        lambda1=lambda+t*dlambda;
        nu1=nu+t*dnu;
        grft1=G*lambda1-ones(N,1)-s*(1./lambda1-1./(c-lambda1));
        r1=[grft1+y'*nu1;y*lambda1];
        r1n=r1'*r1;
        while r1n>(1-alpha*t)^2*rn     %%回溯线搜索，见算法Algorithm 43
            t=beta*t;
            lambda1=lambda+t*dlambda;
            nu1=nu+t*dnu;
            grft1=G*lambda1-ones(N,1)-s*(1./lambda1-1./(c-lambda1));
            r1=[grft1+y'*nu1;y*lambda1];
            r1n=r1'*r1;
        end
        lambda=lambda1;
        nu=nu1;
        Hessft=G+s*diag(1./lambda.^2+1./(c-lambda).^2);
        r=r1;
        rn=r1n;
    end
    s=s/mu;
    grft=G*lambda-ones(N,1)-s*(1./lambda-1./(c-lambda)); 
    Hessft=G+s*diag(1./lambda.^2+1./(c-lambda).^2);
    r=[grft+y'*nu;y*lambda];
    rn=r'*r;
end
S=find(lambda>0.00001);
w=X(:,S)*(lambda(S).*y(S)');
S1=find((lambda>0.00001)&(lambda<c-0.00001));  
nS1=size(S1,1);
if nS1>0                         %%根据不同的情况计算常数项b
    b=(1/nS1)*sum(y(S1)-w'*X(:,S1));
else
    S2=find((lambda<0.00001)&(y'>0));
    S3=find((lambda<0.00001)&(y'<0));
    S4=find((lambda>c-0.00001)&(y'>0));
    S5=find((lambda>c-0.00001)&(y'<0));
    nS2=size(S2,1);
    if nS2>0
        bL1=max(1-w'*X(:,S2));
    else
        bL1=-inf;
    end
    nS5=size(S5,1);
    if nS5>0
        bL2=max(-1-w'*X(:,S5));
    else
        bL2=-inf;
    end
    bL=max([bL1,bL2]);
    nS3=size(S3,1);
    if nS3>0
        bU1=min(-1-w'*X(:,S3));
    else
        bU1=inf;
    end
    nS4=size(S4,1);
    if nS4>0
        bU2=min(1-w'*X(:,S4));
    else
        bU2=inf;
    end
    bU=min([bU1,bU2]);
    if bL>-inf
        b=bL;
    else
        if bU<inf
            b=bU;
        else
            b=0;
        end
    end
    
end

end




