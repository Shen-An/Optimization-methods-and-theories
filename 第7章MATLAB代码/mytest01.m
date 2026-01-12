function mytest01()



load quadraticODRdata.mat x y

N=size(x,2);

[b,J]=quadraticLSestmator(x,y);

J0=J

theta=[b;zeros(N,1)];

gradJ=quadraticODRgrad(theta,x,y)

alpha=0.01;
d=-gradJ;
theta=theta+alpha*d;

beta=theta(1:3);
delta=theta(4:N+3);
e=beta(1)+beta(2)*(x+delta')+beta(3)*(x+delta').^2-y;
%%J=e*e'/2+delta'*delta/2;
J=e*e'/2+delta'*delta/2


