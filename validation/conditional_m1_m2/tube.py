from loc import *
nodes=[0,5,20,44,75,110,146,181,212,236,251,256]
def tube(row):
    k,M,s,H,T,err,r,R,b,j=geom(row)
    z=np.load(f'proof{row}.npz')
    assert np.array_equal(T,z['T'])
    h=z['h'];e=z['axes']
    for i in nodes[:-1]:
        target=f'tube{row}_{i}.npz'
        B=enclose(row,k,M,I(h)*(i/256)+sym(e))
        np.savez(target,l=B.l,h=B.h)
    print(row,cost(),flush=True)
if __name__=='__main__':
    for row in jets:tube(row)
