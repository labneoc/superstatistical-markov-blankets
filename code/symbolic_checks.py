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
"""Symbolic checks (SymPy): large-nu expansion of the leak (theorem 2), zero flux and the
two Helmholtz forms of the projected diffusion (theorem 4), and the observer gains
(proposition 1)."""
import sympy as sp
nu,n,k,d,g=sp.symbols('nu n k d gamma',positive=True)
# ---------- Theorem 2: asymptotics of h_nu(n) and the blanket CMI in 1/nu ----------
eps=sp.symbols('epsilon',positive=True)   # eps = 1/nu
h=(sp.loggamma(nu/2)+n/2*sp.log(nu*sp.pi)-sp.loggamma((nu+n)/2)
   +(nu+n)/2*(sp.polygamma(0,(nu+n)/2)-sp.polygamma(0,nu/2)))
hs=sp.series(h.subs(nu,1/eps),eps,0,3).removeO()
hs=sp.simplify(sp.expand(hs))
print("h_nu(n) ~", sp.collect(sp.expand(hs),eps))
dm,de,db=sp.symbols('d_mu d_eta d_b',positive=True)
H=lambda m: hs.subs(n,m)
cmi=sp.simplify(sp.expand(H(dm+db)+H(de+db)-H(db)-H(dm+de+db)))
print("CMI ~", sp.factor(sp.collect(sp.expand(cmi),eps)))
# ---------- Theorem 4: Markov projection of superstatistics ----------
x,y=sp.symbols('x y',real=True)
A=sp.Matrix([[2,-1],[-1,3]])          # any SPD; d=2
X=sp.Matrix([x,y]); V=(X.T*A*X)[0]/2; dd=2
kk=sp.Rational(3,2)
p=(kk+V)**(-(2*kk+dd)/2)               # multivariate t (nu=2k) up to constant
D=g*(kk+V)/(kk+sp.Rational(dd,2)-1)     # projected (Gyongy) diffusion, scalar
f=-g*A*X                                 # drift unchanged by beta
J=[f[i]*p-sp.diff(D*p,X[i]) for i in range(2)]   # Ito zero-flux
print("Theorem 4, zero flux:", [sp.simplify(Ji) for Ji in J])
# Helmholtz form with Shannon surprisal and state-dependent Gamma=D
I=-sp.log(p)
hel=[sp.simplify(-D*sp.diff(I,X[i])+sp.diff(D,X[i])-f[i]) for i in range(2)]
print("Theorem 4, f = -Gamma grad(-ln p) + div Gamma :", hel)
# q-surprisal is affine in V
q=1+sp.Rational(2,1)/(2*kk+dd)
lnq=lambda z:(z**(1-q)-1)/(1-q)
C=sp.symbols('C',positive=True)
Iq=sp.simplify(-lnq(C*p))
r=sp.powsimp(sp.powdenest(sp.diff(Iq,x)/sp.diff(V,x),force=True),force=True)
print("Theorem 4, d(-ln_q p)/dV =", sp.simplify(r), " (constant => -ln_q p affine in V)")
print("   rho^(1-q)/(k+V) =", sp.simplify(sp.powdenest(p**(1-q)/(kk+V),force=True)))
# ---------- Proposition 1: observer, t-likelihood ----------
e,P=sp.symbols('varepsilon Pi',positive=True)
do=1
negloglik=(2*kk+do)/2*sp.log(1+P*e**2/(2*kk))
grad=sp.diff(negloglik,e)
print("Proposition 1, Shannon gain w(eps)=grad/(Pi*eps):", sp.simplify(grad/(P*e)))
qo=1+sp.Rational(2,1)/(2*kk+do)
pt=C*(1+P*e**2/(2*kk))**(-(2*kk+do)/2)
Iqo=sp.powdenest(sp.expand(-(pt**(1-qo)-1)/(1-qo)),force=True)
print("Proposition 1, q-surprisal of t-likelihood:", sp.expand(Iqo), " -> gain:", sp.simplify(sp.diff(Iqo,e)/(P*e)))
