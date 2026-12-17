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
"""Simulators and estimators used throughout the paper. Exact-in-step schemes:
 - beta: CIR, exact transition (scaled noncentral chi-square), stationary Gamma(k, rate k), corr. time tau.
 - x: OU blocks, exact for beta held constant over dt (dt <= tau/20).
Models (all have conditional NESS N(0,(beta A)^-1) at fixed beta):
 'temp'  : dx = -(gI - Q) A x dt + sqrt(2g/beta) dW      (precision acts as inverse temperature)
 'stiff' : dx = -beta g A x dt + sqrt(2g) dW            (precision acts as stiffness; Q=0)
eps = tau_x/tau, tau_x = 1/(2 g lam_min)."""
import numpy as np
from scipy.linalg import expm
from scipy.spatial import cKDTree
from scipy.special import digamma, gammaln
from scipy.stats import rankdata

def h(n,nu):
    return (gammaln(nu/2)+0.5*n*np.log(nu*np.pi)-gammaln((nu+n)/2)
            +0.5*(nu+n)*(digamma((nu+n)/2)-digamma(nu/2)))
def C_closed(nu,dm=1,de=1,db=1): return h(dm+db,nu)+h(de+db,nu)-h(db,nu)-h(dm+de+db,nu)

def cmi_knn(X,Y,Z,kk=5):
    """Frenzel-Pompe CMI, max-norm, on per-coordinate ranks (CMI is invariant to this)."""
    f=lambda a: np.column_stack([rankdata(c) for c in np.atleast_2d(np.asarray(a).T)])/len(a)
    X,Y,Z=f(X),f(Y),f(Z)
    XYZ=np.hstack([X,Y,Z])
    d,_=cKDTree(XYZ).query(XYZ,k=kk+1,p=np.inf); r=np.nextafter(d[:,-1],0)
    cnt=lambda M: np.asarray(cKDTree(M).query_ball_point(M,r,p=np.inf,return_length=True))-1
    return digamma(kk)-np.mean(digamma(cnt(np.hstack([X,Z]))+1)+digamma(cnt(np.hstack([Y,Z]))+1)-digamma(cnt(Z)+1))

def cir_step(beta,dt,tau,k,rng):
    c=(1-np.exp(-dt/tau))/(2*k)
    return c*rng.noncentral_chisquare(2*k, beta*np.exp(-dt/tau)/c)

def simulate(A,k,eps,N,rng,model='temp',Q=None,g=1.0,Tmult=20,return_W=False):
    d=A.shape[0]; lam,Vec=np.linalg.eigh(A); rmin=2*g*lam.min(); rmax=2*g*lam.max()
    beta=rng.gamma(k,1/k,N)
    Ainv=np.linalg.inv(A); Lc=np.linalg.cholesky(Ainv)
    x=(rng.standard_normal((N,d))@Lc.T)/np.sqrt(beta)[:,None]       # adiabatic start
    W=np.repeat((1/beta)[:,None],d,1)
    if eps==0: return x,beta,(W if return_W else None)
    tau=1/(rmin*eps); dt=min(tau/20,0.5/rmax); T=Tmult/rmin; steps=int(np.ceil(T/dt)); dt=T/steps
    if model=='temp':
        B=(g*np.eye(d)-(Q if Q is not None else 0))@A
        M=expm(-B*dt); S=Ainv-M@Ainv@M.T; S=(S+S.T)/2; Ls=np.linalg.cholesky(S)
        r=2*g*lam; decay=np.exp(-r*dt)
        for _ in range(steps):
            x=x@M.T+(rng.standard_normal((N,d))@Ls.T)/np.sqrt(beta)[:,None]
            if return_W: W=W*decay+(1-decay)*(1/beta)[:,None]
            beta=cir_step(beta,dt,tau,k,rng)
    elif model=='stiff':
        y=x@Vec
        for _ in range(steps):
            a=np.exp(-beta[:,None]*g*lam*dt)
            y=a*y+np.sqrt((1-a**2)/(beta[:,None]*lam))*rng.standard_normal((N,d))
            beta=cir_step(beta,dt,tau,k,rng)
        x=y@Vec.T
    return x,beta,(W if return_W else None)

def gauss_cmi_given_W(A,W):
    """Exact CMI(mu;eta|b, beta-path) for the temp model, Q=0: average Gaussian CMI given W."""
    lam,V=np.linalg.eigh(A)
    P=np.einsum('ij,nj,kj->nik',V,lam/W,V)          # precision matrices
    rho=-P[:,0,2]/np.sqrt(P[:,0,0]*P[:,2,2])         # partial corr mu-eta given b
    return np.mean(-0.5*np.log1p(-rho**2))
