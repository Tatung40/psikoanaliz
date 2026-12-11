# Durable pre-batching source identities

Main ancestor eb6faf403a8ff0a8a1cd4e64ebdc9eff3b624a2b contains the same adapter
blob c71a422a7768ddf91544669aad87af30f686baf8 and original 699-cell inventory blob
2761fcf27a47c685f4e0c6b3a1993ac847de4a1c as research checkpoint3efc4ed.
BASELINE_ADAPTER.py.txt preserves those exact adapter bytes, independently
checked against the original historical SHA256/blob already in PRODUCTION_AMENDMENT.
Inventory verification uses its pinned main-ancestor blob, preserving every byte.
Historical source/run provenance is unchanged; no research ref is required at test runtime.

P3 S-X2, 4PL Q and frozen_audit now use core.historical_source for the documented
adapter-only reversal. Source caches still hash actual current bytes. All gates,
scope, ledger checks, output arithmetic and rejection of unregistered edits remain.
Other audited source families: global-fit production/standalone and 4PL frozen
auditor already use documented reversal or source_pins; immutable proof manifests
continue to carry their original identities. No archived hash is replaced.
