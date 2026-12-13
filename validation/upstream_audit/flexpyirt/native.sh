set -eu
{
echo '#include <Rcpp.h>
using namespace Rcpp;
using std::vector;'
sed -n '22p' mirt/src/Misc.h
sed -n '365,371p' mirt/src/Misc.cpp
sed -n '30,53p' mirt/src/traceLinePts.cpp
sed -n '54,92p;212,242p' TAM/src/tam_rcpp_calc_prob.cpp
cat <<'CPP'
RcppExport SEXP trace_mirt(SEXP v, SEXP t){
 BEGIN_RCPP
 NumericMatrix th(t); NumericVector ot(1); vector<double> P(2*th.nrow());
 P_dich(P,as<vector<double>>(v),th,ot,th.nrow(),1);
 return wrap(P);
 END_RCPP
}
RcppExport SEXP tam_exp(SEXP x,SEXP d){
 return tam_rcpp_calc_prob_subtract_max_exp(NumericVector(x),IntegerVector(d));
}
RcppExport SEXP tam_norm(SEXP x,SEXP d){
 return tam_rcpp_tam_mml_calc_prob_R_normalize_rprobs(NumericVector(x),IntegerVector(d));
}
CPP
} >kernels.cpp
g++ -std=c++17 -fPIC -shared -I"$R_INCLUDE" -I"$RCPP_INCLUDE" kernels.cpp -o kernels.so
