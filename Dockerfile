# Container-based production deployment for the R-backed MFRM module.
# Streamlit Community Cloud does not build this Dockerfile.
FROM python:3.11-slim-bookworm
ENV DEBIAN_FRONTEND=noninteractive PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends \
    r-base r-base-dev build-essential gfortran libblas-dev liblapack-dev \
    libcurl4-openssl-dev libssl-dev libxml2-dev libicu-dev libnlopt-dev cmake libuv1-dev \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements-linux-py311.lock ./
RUN python -m pip install --no-cache-dir --require-hashes -r requirements-linux-py311.lock
# Exact validated TAM version; fail the image build if unavailable.
RUN Rscript -e 'options(repos=c(CRAN="https://cloud.r-project.org")); install.packages("remotes"); remotes::install_version("TAM",version="4.3-25",upgrade="never",dependencies=NA); stopifnot(as.character(packageVersion("TAM"))=="4.3.25")'
# Optional native R mirt backend (advanced MIRT): exact pinned version at build time only; never installed during analysis.
RUN Rscript -e 'options(repos=c(CRAN="https://cloud.r-project.org")); install.packages(c("jsonlite","nloptr")); remotes::install_version("Deriv",version="4.2.0",upgrade="never"); remotes::install_version("mirt",version="1.48",upgrade="never",dependencies=NA); stopifnot(as.character(packageVersion("mirt"))=="1.48"); library(nloptr); library(jsonlite)'
# Canonical univariate G-theory runtime: same source pin as independent R evidence.
# Provision at image build only; the app never installs or substitutes an estimator.
COPY scripts/install_gtheory_runtime.R /tmp/install_gtheory_runtime.R
RUN Rscript /tmp/install_gtheory_runtime.R runtime && rm /tmp/install_gtheory_runtime.R
COPY . .
RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin psych
USER psych
ENV HOME=/home/psych
RUN python -c 'from core.mfrm import engine_available; ok,why=engine_available(); assert ok,why; print("MFRM R/TAM READY")'
RUN python -c 'from core.mirt_r_backend import engine_available; ok,why=engine_available(); assert ok,why; print("MIRT R BACKEND READY", why)'
# Exercise the actual G-study REML bridge as the unprivileged server user.
RUN python -c 'from core.generalizability_advanced import analyze, example; import numpy as np; d=example("balanced").query("r == 0"); r=analyze(d,"p x i",{"p":"p","i":"i"},"score",engine="REML"); assert r["status"]=="LIBRARY TESTED",r["settings"]["convergence"]; assert np.isfinite(r["g"].to_numpy()).all() and not r["d"].empty; print("GTHEORY R REML READY")'
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=10s --start-period=90s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health',timeout=5)" || exit 1
CMD ["streamlit","run","container_app.py","--server.address=0.0.0.0","--server.port=8501","--server.headless=true"]
