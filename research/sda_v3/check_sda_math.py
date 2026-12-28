"""Independent tests of the spherical fixed-rate delta recurrence. Uses the standard library."""
from fractions import Fraction as F
from itertools import product

def risk(n,d,b,r,m):
    g=b*b/(d*(d+2))
    a=1-2*b/d+2*g
    u=t=0
    for i in range(n):
        u=a*u+i*(g*m+b*b*r/d)+(1-b)**2*m/d+b*b*r
        m=(1-b*(2-b)/d)*m+b*b*r
        t=(1-b/d)*t+b*r
    return r+(u-2*t)/n

def dot(x,y):
    return sum(i*j for i,j in zip(x,y))

def exact(n,w,h,amp):
    # Uniform 4D axis/corner design, antipodes collapsed by a simultaneous sign flip
    # of key and scalar noise. Keys are x/2, learning rate h/2, residual e=E/D.
    keys=[tuple(2*int(i==j) for i in range(4)) for j in range(4)]
    keys+=[(1,)+k for k in product((-1,1),repeat=3)]
    cases=list(product(keys,(-amp,amp)))
    total=0
    for path in product(cases,repeat=n):
        E=[-v for v in w]
        D=1
        for x,eps in path:
            c=2*eps*D-dot(x,E)
            E=[8*v+h*xi*c for v,xi in zip(E,x)]
            D*=8
        total+=sum((dot(x,E)-2*D*eps)**2 for x,eps in path)
    return F(total,len(cases)**n*n*(2*D)**2)

if __name__=='__main__':
    count=0
    for w,amp in [((0,0,0,0),1),((1,2,-1,1),0),((1,2,-1,1),1)]:
        for n,h in product((1,2,3),(1,2)):
            theory=risk(n,4,F(h,2),F(amp**2),F(dot(w,w)))
            direct=exact(n,w,h,amp)
            assert theory==direct, (theory,direct)
            count+=1
    print('4D exact moment checks:',count)
    for n in (128,512,2048):
        m=n//2
        b=min(1,1.2*32/m)
        row=(.5-10/n,.5*risk(n,32,.05,1.,0.),.5*risk(m,32,.05,1.,0.),.5*risk(m,32,b,1.,0.))
        print(n,'KV, all, discard, scaled',*(f'{v:.6f}' for v in row))
