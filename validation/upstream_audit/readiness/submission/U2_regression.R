# Run in the installed patched nleqslv package. Archived fn regression passed; jac retention is a supplied extension.
library(nleqslv)
held <- copy <- list()
fn <- function(x) {
    held[[length(held)+1L]] <<- x
    copy[[length(copy)+1L]] <<- x+0
    x-c(1,2)
}
jh <- jc <- list()
jac <- function(x) {
    jh[[length(jh)+1L]] <<- x
    jc[[length(jc)+1L]] <<- x+0
    diag(2)
}
r <- nleqslv(c(0,0),fn,jac=jac,method="Newton",global="none")
stopifnot(identical(do.call(rbind,held),do.call(rbind,copy)),r$termcd==1L,
          isTRUE(all.equal(r$x,c(1,2))),length(jh)>0L,
          identical(do.call(rbind,jh),do.call(rbind,jc)))
