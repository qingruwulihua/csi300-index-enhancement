"""Full factor covariance, convex active-risk budget and asymmetric costs."""
import numpy as np,clarabel as cl
import scipy.sparse as sp
from portfolio import _z,NAME,INDUSTRY,BETA,TE,TURN
def solve(score,eligible,w,base,risk,buy,sell,initial):
    # Variables: active stocks, absolute trades, common exposures, turnover slack.
    take=np.flatnonzero(eligible)
    n=len(take)
    groups=risk.groups[take]
    E=np.vstack((risk.beta[take],risk.styles[take].T,np.eye(risk.groups.max()+1)[groups,1:].T))
    k=len(E);N=2*n+k+1
    b=base[take];u=w[take]-b
    lo=-np.minimum(b,NAME);hi=np.full(n,NAME)
    lo[~np.isfinite(score[take])]=hi[~np.isfinite(score[take])]=0
    A=sp.eye(N,format='csr')
    X=A[:n];T=A[n:2*n];F=A[2*n:-1];S=A[-1:]
    L=np.r_[BETA,.20,.20,.20,np.full(k-4,INDUSTRY)]
    M=risk.factors
    v=risk.specific[take]
    factor=sp.csr_matrix(M)@F
    # Annualized risk squared scaled to a 3-session prediction horizon.
    P=sp.block_diag([sp.diags(v),sp.csc_matrix((n,n)),sp.csc_matrix(M.T@M),sp.csc_matrix((1,1))])
    P=sp.triu(P*120*3/252,format='csc')
    q=np.r_[-.0015*_z(score,eligible)[take]+(buy-sell)/2,np.full(n,(buy+sell)/2),np.zeros(k),.1]
    eq=sp.vstack([X.sum(axis=0),sp.csr_matrix(E)@X-F])
    ineq=sp.vstack([X,-X,X-T,-X-T,F,-F,T.sum(axis=0)-S,-S])
    rhs=np.r_[hi,-lo,u,-u,L,L,(2. if initial else TURN*2)-w[~eligible].sum(),0.]
    soc=sp.vstack([sp.csr_matrix((1,N)),sp.diags(np.sqrt(v))@X,factor])
    matrix=sp.vstack([eq,ineq,soc],format='csc')
    bounds=np.r_[np.zeros(k+1),rhs,TE,np.zeros(n+M.shape[0])]
    cones=[cl.ZeroConeT(k+1),cl.NonnegativeConeT(len(rhs)),cl.SecondOrderConeT(soc.shape[0])]
    settings=cl.DefaultSettings();settings.verbose=False;settings.max_threads=1
    solution=cl.DefaultSolver(P,q,matrix,bounds,cones,settings).solve()
    if str(solution.status) not in ('Solved','AlmostSolved'):raise RuntimeError(solution.status)
    target=np.zeros_like(w);target[take]=np.maximum(b+solution.x[:n],0)
    target[target<1e-8]=0
    return target/target.sum()
