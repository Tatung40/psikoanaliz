# Minimal reproducer: nleqslv 3.3.7 mutates the argument vector after fn returned.
library(nleqslv)
held<-list();copy<-list()
fn<-function(x){held[[length(held)+1L]]<<-x;copy[[length(copy)+1L]]<<-x+0;x-c(1,2)}
invisible(nleqslv(c(0,0),fn,jac=function(x)diag(2),method="Newton",global="none"))
print(do.call(rbind,copy))  # expected: 0 0 / 0 0 / 1 2 (values at call time)
print(do.call(rbind,held))  # observed: 1 2 / 1 2 / 1 2 (retained references overwritten)
stopifnot(identical(do.call(rbind,held),do.call(rbind,copy)))  # fails on 3.3.7
