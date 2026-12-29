# Match the declared anchor inclusion, population and score ranges.
library(equate)
stopifnot(packageVersion("equate") == "2.0.9")
result <- list()
for (internal in c(TRUE,FALSE)){
  path <- if(internal) "examples/equating/internal.csv" else "validation/equating/fixtures/ctt_neat.csv"
  d <- read.csv(path)
  make <- function(g) freqtab(d[d$group==g,c("total","anchor")],scales=list(0:20,0:8))
  for (m in c("mean","linear","true")){
    r <- equate(make("P"),make("Q"),type=if(m=="mean")"mean" else "linear",
                method="levine", internal=internal,lts=m=="true",ws=.5)
    result[[paste(internal,m)]] <- unname(r$concordance$yx)
  }
}
jsonlite::write_json(result,"validation/linking_review/levine.json",digits=17,pretty=TRUE)
