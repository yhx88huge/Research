c1 = 5;
c2 = 10;
d1 = 2;
d2 = 1.5;
mu1 = 1;
mu2 = 0.1;
r = linspace(0,1,100);
h = (1/mu2+c2*d2)-mu1*exp(-mu2*(c1*(d1+d2*r)-c2*d2))/(mu2*(mu1+mu2))...
    +mu1*exp(-mu2*(2*c1*(d1+d2*r)-c2*(2*d2-d2*r)))/(2*mu2*(mu1+2*mu2));
plot(r,h);
x = (log((2*c1*d2+c2*d2)*(mu1+mu2)/(2*c1*d2*(mu1+2*mu2)))-mu2*(c1*d1-c2*d2))...
    /(mu2*d2*(c1+c2));
hold on
plot(x,h(round(100*x)),'*');
ylabel('时延期望/s');
xlabel('任务重叠比r');
title('时延期望随任务重叠比变化曲线');
