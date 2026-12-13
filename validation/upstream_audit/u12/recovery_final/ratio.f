      logical function u12ratio(theta,gamma,dx,dp,stx,stp,p,rr)
      use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
      implicit none
      double precision theta,gamma,dx,dp,stx,stp,p,rr
      double precision h,tn,gn,dn,pn,den,factor,qn,rnew,cutoff,v(4)
      integer eh,i
      u12ratio=.false.
      if (radix(1d0).ne.2.or.digits(1d0).ne.53) return
      if (maxexponent(1d0).ne.1024) return
      if (minexponent(1d0).ne.-1021) return
      if (.not.ieee_is_finite(theta)) return
      if (.not.ieee_is_finite(gamma)) return
      if (.not.ieee_is_finite(dx)) return
      if (.not.ieee_is_finite(dp)) return
      if (.not.ieee_is_finite(stx)) return
      if (.not.ieee_is_finite(stp)) return
      if (.not.ieee_is_finite(p)) return
      if (.not.(stx.ge.0d0.and.stp.gt.stx.and.dx.lt.0d0.and.
     + theta.lt.0d0.and.gamma.gt.0d0)) return
      h=max(abs(theta),gamma)
      if (abs(dx).gt.h.or.abs(dp).gt.h) return
      if (h.lt.tiny(1d0)/(8d0*epsilon(1d0))) return
      eh=exponent(h)
      v(1)=theta
      v(2)=gamma
      v(3)=dx
      v(4)=dp
      do i=1,4
        if (v(i).ne.0d0) then
          if (exponent(abs(v(i)))-eh.lt.-1018) return
        endif
      enddo
      tn=theta/h
      gn=gamma/h
      dn=dx/h
      pn=dp/h
      cutoff=8d0*epsilon(1d0)*(abs(tn)+abs(gn)+abs(dn))
      if (abs(p).gt.cutoff*h) return
      den=tn-gn
      factor=1d0-pn/den
      qn=(gn-dn)+gn+pn
      if (.not.(factor.ge..5d0.and.factor.le.2d0.and.
     + qn.ge..5d0.and.qn.le.4d0)) return
      rnew=(-dn)*(factor/qn)
      if (.not.ieee_is_finite(rnew)) return
      if (.not.(rnew.ge.tiny(1d0).and.rnew.lt.1d0)) return
      rr=rnew
      u12ratio=.true.
      end

      logical function u12gain(gain,tol,sc)
      use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
      implicit none
      double precision gain,tol,sc
      u12gain=.false.
      if (.not.ieee_is_finite(gain)) return
      if (.not.ieee_is_finite(tol)) return
      if (.not.ieee_is_finite(sc)) return
      if (.not.(gain.gt.0d0.and.tol.ge.0d0.and.sc.ge.1d0)) return
      if (tol.gt.huge(1d0)/sc) return
      u12gain=gain.gt.tol*sc
      end
