suppressMessages(library(lavaan)); X<-read.csv("X1.csv")
for(m in c('F1=~a+b+c\nF2=~d+e+f','F1=~a+b+c+d\nF2=~d+e+f')){f<-cfa(m,X,std.lv=TRUE,meanstructure=TRUE); print(round(fitMeasures(f,c("logl","npar","aic","bic","chisq","df")),3))}
