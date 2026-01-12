function gh=ghat(theta,thetak,s,X,y)
%%这个函数实现教材10.4.3节中的公式(10.210)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
gh=0.5*(X*thetak-y)'*(X*thetak-y)+(theta-thetak)'*X'*(X*thetak-y)...
    +(1/(2*s))*(theta-thetak)'*(theta-thetak);
end
