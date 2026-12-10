# Dependencies installed together by setup-r-dependencies; fail before source build if any unavailable.
d <- read.dcf("pinned_mirt_DESCRIPTION")
stopifnot(d[1,"Version"]=="1.48.7")
spec <- unique(trimws(unlist(strsplit(paste(d[1,c("Depends","Imports","LinkingTo")],collapse=","),","))))
dir.create("verification-output",showWarnings=FALSE)
rows <- lapply(spec,function(s) {
    name <- sub("\\s*\\(.*","",s)
    version <- if(name=="R")getRversion() else if(requireNamespace(name,quietly=TRUE))packageVersion(name) else NA
    ok <- !is.na(as.character(version))
    if(grepl("\\(",s)) {
        constraint <- sub(".*\\((.*)\\).*","\\1",s)
        parts <- strsplit(trimws(constraint),"\\s+")[[1L]]
        stopifnot(parts[1L]==">=")
        ok <- ok && utils::compareVersion(as.character(version),parts[2L])>=0
    }
    data.frame(package=name,version=as.character(version),available=ok)
})
table <- do.call(rbind,rows)
write.csv(table,"verification-output/build_dependencies.csv",row.names=FALSE)
stopifnot(all(table$available))
