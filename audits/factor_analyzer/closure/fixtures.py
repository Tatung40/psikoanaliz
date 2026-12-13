import numpy as np, sys; sys.path.insert(0,"/home/claude/audit")
from fix import exact_data
N=300
S_ridge=np.array([[1,0,0],[0,1,.3],[0,.3,1]])                   # lambda_a=0, only lambda_b*lambda_c identified
L=np.full(6,.7); S_phi=np.outer(L,L); S_phi[:3,3:]=S_phi[3:,:3]=.55; np.fill_diagonal(S_phi,1)  # rho_hat > 1
S_hey=np.array([[1,.3,.3],[.3,1,1e-3],[.3,1e-3,1]])             # exact MLE: lambda_a=sqrt(90), psi_a=-89
FIX={"ridge":(S_ridge,{"F":list("abc")}),"phi":(S_phi,{"F1":list("abc"),"F2":list("def")}),"hey":(S_hey,{"F":list("abc")})}
if __name__=="__main__":
    for k,(S,_) in FIX.items():
        print(k,"min eig S",np.linalg.eigvalsh(S).min()); np.savetxt(f"closure/{k}.csv",exact_data(S,N),delimiter=",",header=",".join("abcdef"[:S.shape[0]]),comments="",fmt="%.17g")
