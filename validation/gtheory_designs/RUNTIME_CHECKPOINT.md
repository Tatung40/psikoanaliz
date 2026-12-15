# PR298 R runtime correction

Observed failures:49452137045/job152227943845 failed pak resolution (gtheory absent; jsonlite/glmmTMB/lme4 conflicts).49452137215/job152227944920 produced five G-example UI errors; its workflow never provisioned the canonical R/lme4 runtime, and the old assertion did not emit error text.

The shared setup reuses R4.6.1 and direct R installation from the existing successful reference workflow. lme4 remains exactly2.1-0 at cran/lme44370052c3e7b5a6d66480ee5c652a5f1d5a2eb89. Archived gtheory0.1.2 remains a mandatory validation reference, installed from inspected source505281bcd38f9b85e976c1cf3c8c1ebbcce88434 rather than the current CRAN index. glmmTMB remains mandatory for its two registered comparisons. Source identity, versions and actual namespace loading are checked. No dependency/reference or scientific gate is removed.

Both the eight-case reference job and live-example job provision the same runtime. The latter sets REQUIRE_GT_UI_R=1, so missing R cannot count as PASS. Python-only general suites test explicit unavailability/no-fallback behavior for those same UI paths, with execution recorded in JUnit; this creates no skip and claims no numerical comparison. Dedicated live CI must execute all five real R fits and retain all original result assertions. Historical GeneralizIT invocation is forbidden in those tests.

The production Docker image runs the same runtime-mode installer at image build and fails if pin/loading checks fail. Analysis never installs packages. Community Cloud does not use Docker; an administrator must provision the same R runtime there, otherwise analysis remains explicitly unavailable. No deployed service was modified or claimed verified.

Original model code, historical hashes, thresholds, failures and all699 statuses remain unchanged. Only build/CI provisioning and stricter UI diagnostics changed. New execution pending automatic CI; no manual reruns, polling or merge.
