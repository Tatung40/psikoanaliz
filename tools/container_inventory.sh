#!/bin/sh
# Inventory of a built image (run INSIDE the container): OS packages, R packages and Python distributions with licences.
# usage: docker run --rm --entrypoint sh IMAGE tools/container_inventory.sh > container_inventory.json
set -eu
echo '{"os_packages":['
dpkg-query -W -f='${Package}\t${Version}\t${source:Package}\t${source:Version}\n' | awk -F'\t' 'BEGIN{s=""}{gsub(/"/,"",$0);printf "%s{\"package\":\"%s\",\"version\":\"%s\",\"source\":\"%s\",\"source_version\":\"%s\",\"copyright\":\"/usr/share/doc/%s/copyright\"}",s,$1,$2,$3,$4,$1;s=","}'
echo '],"r_packages":'
Rscript -e 'ip <- as.data.frame(installed.packages(fields = c("License","Author","Repository")), stringsAsFactors = FALSE); cat(jsonlite::toJSON(ip[, c("Package","Version","LibPath","Priority","License","Repository")], dataframe = "rows", auto_unbox = TRUE))'
echo ',"python":'
python -c 'import json,importlib.metadata as m; print(json.dumps(sorted(({"name":d.metadata["Name"],"version":d.version,"license_expression":d.metadata.get("License-Expression"),"license":(d.metadata.get("License") or "")[:120]} for d in m.distributions()), key=lambda x: x["name"].lower())))'
echo '}'
