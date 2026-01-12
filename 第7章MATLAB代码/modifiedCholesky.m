function [L,D,modify]=modifiedCholesky(H,beta,delta)
%%这个函数实现修改的Cholesky分解
%%输入参数：H——实对称矩阵, beta, delta——两个正实数，用于控制修改矩阵的条件数
%%输出参数：L——对角元素为1的下三角矩阵，D——对角矩阵，对角元素大于0，
%%         当H正定且条件数不太大时H=LDL'，否则LDL'是H的近似
%%         modify——逻辑变量，当H正定且条件数不太大时，做的是传统Cholesky分解，没有修改，
%%         此时modify=0；否则有修改，modify=1.
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

n=size(H,1);
L=diag(ones(n,1));
D=zeros(n,n);
C=zeros(n,n);
modify=0;
for j=1:n
    for i=j:n
        C(i,j)=H(i,j);
        for s=1:j-1
            C(i,j)=C(i,j)-D(s,s)*L(i,s)*L(j,s);
        end
    end
    if j<n
        thet=max(abs(C(j+1:n,j)));
    else
        thet=0;
    end
    
    m1=max((thet*thet)/(beta*beta),delta);
    if C(j,j)>m1
        D(j,j)=C(j,j);
    else
        D(j,j)=max(abs(C(j,j)),m1);
        modify=1;
    end
    for i=j+1:n
        L(i,j)=C(i,j)/D(j,j);
    end
end

end

