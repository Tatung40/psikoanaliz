import numpy as np
from fix import exact_data
L=np.zeros((9,3)); L[0:3,0]=[.8,.7,.6]; L[3:6,1]=[.75,.6,.5]; L[6:9,2]=[.7,.55,.45]; L[2,1]=.3
Ph=np.array([[1,.5,.3],[.5,1,.2],[.3,.2,1]])
R=L@Ph@L.T; np.fill_diagonal(R,1)
R[0,8]=R[8,0]=R[0,8]+.06; R[4,7]=R[7,4]=R[4,7]-.05   # mild misfit -> nonzero chi-square
N=500; X=exact_data(R,N,seed=3)
if __name__=="__main__": np.savetxt("XE.csv",X,delimiter=",",header=",".join(f"x{i}" for i in range(1,10)),comments="",fmt="%.17g")
