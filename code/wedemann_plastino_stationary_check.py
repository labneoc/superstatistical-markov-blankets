# -----------------------------------------------------------------------------
# Shared precision fluctuations break Markov blankets: superstatistics links
# nonadditive entropy to the free energy principle -- code accompanying the paper.
#
# Author:      Bruno Duarte Gomes <brunodgomes@ufpa.br>
# Affiliation: Laboratório de Neurofisiologia Eduardo Oswaldo Cruz, Instituto de
#              Ciências Biológicas, and Laboratório de Simulação e Biologia
#              Computacional, Centro de Computação de Alto Desempenho e
#              Inteligência Artificial, Universidade Federal do Pará (UFPA),
#              Belém, PA, Brazil
# Repository:  https://github.com/labneoc/superstatistical-markov-blankets
# Licence:     MIT (see LICENSE). Copyright (c) 2026 Bruno Duarte Gomes
# -----------------------------------------------------------------------------
"""Checks of the nonlinear Fokker-Planck results of Wedemann & Plastino (ICANN 2020):
(1) the stationary solution needs the factor 1/(2-q) in the q-exponential;
(2) in the H-theorem (their eq. 25) the gradient of phi0 enters with a + sign."""
import sympy as sp, numpy as np
x,y=sp.symbols('x y',real=True)
def run(q,D):
    eq=lambda z: (1+(1-q)*z)**(1/(1-q))
    out={}
    phi=x**2/2; K=-sp.diff(phi,x)
    for name,c in [("paper e_q(-phi/D)",D),("fixed e_q(-phi/((2-q)D))",(2-q)*D)]:
        rho=eq(-phi/c)
        r=sp.diff(D*sp.diff(rho**(2-q),x),x)-sp.diff(K*rho,x)
        f=sp.lambdify(x,r,'numpy'); xs=np.linspace(-0.8,0.8,9)
        out[name]=np.max(np.abs(f(xs)))
    phi2=x**2/2+2*y**2; gx,gy=sp.diff(phi2,x),sp.diff(phi2,y); Qv=1.5
    rho2=eq(-phi2/((2-q)*D)); Kx,Ky=-gx+Qv*gy,-gy-Qv*gx
    r=(sp.diff(D*sp.diff(rho2**(2-q),x),x)+sp.diff(D*sp.diff(rho2**(2-q),y),y)
       -sp.diff(Kx*rho2,x)-sp.diff(Ky*rho2,y))
    f=sp.lambdify((x,y),r,'numpy'); g=np.linspace(-0.4,0.4,7); X,Y=np.meshgrid(g,g)
    out["2D fixed + solenoidal Q"]=np.max(np.abs(f(X,Y)))
    return out
for q in [0.7,1.3]:
    print("q=",q, run(sp.Rational(int(q*10),10),sp.Rational(1,2)))
a,b=np.array([0.3,0.9,1.5]),np.array([0.2,0.4,0.1]); q=1.3
eq=lambda z:(1+(1-q)*z)**(1/(1-q))
print("q-product identity err:",np.max(abs(eq(-a)*eq(-b)-eq(-(a+b-(1-q)*a*b)))))
print("additive potential factorizes? err:",np.max(abs(eq(-a)*eq(-b)-eq(-(a+b)))))

# (2) H-theorem, their eq. (24)-(25), one dimension, G = 1, K = -phi0'(x) (no solenoidal part).
# F = D int (rho^(2-q) - rho)/(1-q) dx + int phi0 rho dx has functional derivative
# mu = D (2-q)/(1-q) rho^(1-q) + phi0 (+ const), and the NLFPE (their eq. 9) can be written
# d rho/dt = d/dx [ rho d mu/dx ].  Then dF/dt = -int rho (d mu/dx)^2 <= 0, i.e. the bracket
# in their eq. (25) must contain "+ d phi0/dx".  We check which sign reproduces the NLFPE.
qs, Ds = sp.symbols('q D', positive=True)
r = sp.Function('rho')(x); p0 = sp.Function('phi0')(x)
nlfpe = Ds*sp.diff((2-qs)/(1-qs)*r*sp.diff(r**(1-qs), x), x) + sp.diff(r*sp.diff(p0, x), x)   # eq. (9), K = -phi0'
for sign, label in ((+1, "+ dphi0/dx (corrected)"), (-1, "- dphi0/dx (as printed)")):
    mu = Ds*(2-qs)/(1-qs)*r**(1-qs) + sign*p0
    diff = sp.simplify(sp.expand(sp.diff(r*sp.diff(mu, x), x) - nlfpe))
    print(f"eq. (25) bracket with {label}: NLFPE - d/dx[rho dmu/dx] = {diff}")
