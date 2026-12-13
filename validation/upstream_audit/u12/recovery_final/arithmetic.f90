program probe
 use, intrinsic :: ieee_arithmetic
 use, intrinsic :: ieee_exceptions
 implicit none
 logical u12ratio,u12gain,ok,ov,un,iv,dz
 double precision r
 call ieee_set_flag(ieee_all,.false.)
 ok=u12ratio(-3d100,3d100,-1d0,4d0,0d0,1d0,0d0,r)
 if(.not.ok.or.r.le.0d0.or.r.ge.1d0) stop 1
 ok=u12ratio(-3d100,3d100,-1d0,-4d0,0d0,1d0,0d0,r)
 if(.not.ok) stop 2
 ok=u12ratio(3d100,-3d100,1d0,-4d0,1d0,0d0,0d0,r)
 if(ok) stop 3
 ok=u12ratio(-3d-300,3d-300,-1d-301,4d-301,0d0,1d0,0d0,r)
 if(ok) stop 4
 ok=u12ratio(-3d307,3d307,-1d0,4d0,0d0,1d0,0d0,r)
 if(ok) stop 5
 if(.not.u12gain(1d0,0d0,1d0)) stop 6
 if(u12gain(1d0,huge(1d0),huge(1d0))) stop 7
 call ieee_get_flag(ieee_overflow,ov)
 call ieee_get_flag(ieee_underflow,un)
 call ieee_get_flag(ieee_invalid,iv)
 call ieee_get_flag(ieee_divide_by_zero,dz)
 if(ov.or.un.or.iv.or.dz) stop 8
 print *, 'FORTRAN SCOPED ARITHMETIC PASS'
end program
