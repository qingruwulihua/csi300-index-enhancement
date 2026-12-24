"""Convex receding horizon with a one-session and a remaining two-session block."""
import numpy as np
import scipy.sparse as sp
import clarabel as cl
NAME,SECTOR,BETA,STYLE,TURN,TE=.008,.015,.04,.20,.10,.06
def target(alpha,eligible,w,base,risk,initial=False,buy=.0005,sell=.001,risk_scale=1.):
    # Each row of alpha forecasts the entire incremental block, in returns.
    steps=len(alpha)
    assert steps in (1,2)
    idx=np.flatnonzero(eligible)
    n=len(idx);b=base[idx]
    g=risk.groups[idx]
    expo=np.vstack((risk.beta[idx],risk.styles[idx].T,np.eye(risk.groups.max()+1)[g,1:].T))
    limits=np.r_[BETA,[STYLE]*3,np.full(len(expo)-4,SECTOR)]
    k=expo.shape[0];block=2*n+k+1
    I=sp.eye(block*steps,format='csr')
    v=risk.specific[idx];M=risk.factors
    risk_root=sp.csr_matrix(M)
    H=sp.block_diag([sp.diags(v),sp.csc_matrix((n,n)),sp.csc_matrix(M.T@M),sp.csc_matrix((1,1))],format='csc')
    lo=np.maximum(-b,-NAME);hi=np.full(n,NAME)
    known=np.isfinite(alpha[0,idx]);lo[~known]=hi[~known]=0.
    eq=[];ine=[];rhs=[];soc=[];bound=[];objective=np.zeros(block*steps);hess=[]
    for j in range(steps):
        A=I[j*block:(j+1)*block]
        X=A[:n];T=A[n:2*n];F=A[2*n:-1];S=A[-1:]
        delta=X if not j else X-prev
        prior=w[idx]-b if not j else np.zeros(n)
        turnover=(2. if initial and not j else 2*TURN)-(w[~eligible].sum() if not j else 0.)
        dur=3 if steps==1 else 1+j
        hess.append(H*(120*dur/252)*risk_scale**2)
        objective[j*block:(j+1)*block]=np.r_[-np.nan_to_num(alpha[j,idx]),np.full(n,(buy+sell)/2),np.zeros(k),.1]
        # Each block is fully invested, so the signed fee term is constant.
        eq.extend([X.sum(axis=0),sp.csr_matrix(expo)@X-F])
        ine.extend([X,-X,delta-T,-delta-T,F,-F,T.sum(axis=0)-S,-S])
        rhs.extend([hi,-lo,prior,-prior,limits,limits,[turnover,0.]])
        soc.append(sp.vstack([sp.csr_matrix((1,steps*block)),sp.diags(np.sqrt(v))@X,risk_root@F]))
        bound.append(np.r_[TE/risk_scale,np.zeros(n+M.shape[0])])
        prev=X
    A=sp.vstack([*eq,*ine,*soc],format='csc')
    bnd=np.concatenate([np.zeros(steps*(k+1)),*rhs,*bound])
    cones=[cl.ZeroConeT(steps*(k+1)),cl.NonnegativeConeT(sum(map(len,rhs))),*[cl.SecondOrderConeT(len(a)) for a in bound]]
    cfg=cl.DefaultSettings();cfg.verbose=False;cfg.max_threads=1
    cfg.tol_gap_abs=2e-8;cfg.tol_gap_rel=2e-8
    sol=cl.DefaultSolver(sp.triu(sp.block_diag(hess),format='csc'),objective,A,bnd,cones,cfg).solve()
    if str(sol.status) not in ('Solved','AlmostSolved'):raise ArithmeticError(sol.status)
    y=np.zeros_like(w); y[idx]=np.maximum(0,b+sol.x[:n]);y[y<1e-8]=0
    y/=y.sum()
    return y
