"""Source/runtime-bound V2 parity certificate verification.

The certificate is produced by CI from frozen independent R evidence and the
current Python implementation.  This module never runs R and never repairs or
infers a passing certificate.
"""
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'validation/evidence/joint_dif_receipt_v2/PARITY_MANIFEST.json'
SCHEMA = 'joint_dif_parity/1'
RUNTIME_KEYS = ('python', 'python_build', 'numpy', 'scipy', 'mirt', 'pandas', 'platform')


def canonical_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False, allow_nan=False).encode('utf-8')


def manifest_id(payload):
    body = dict(payload)
    body.pop('manifest_id', None)
    return hashlib.sha256(canonical_bytes(body)).hexdigest()


def verify_manifest(engine, manifest=None):
    """Return the exact certificate id, or ``None`` on any mismatch."""
    try:
        if manifest is None:
            manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))
        if manifest.get('schema') != SCHEMA or manifest.get('status') != 'PASS':
            return None
        if manifest.get('manifest_id') != manifest_id(manifest):
            return None
        if manifest.get('source_sha256') != engine.get('source_sha256'):
            return None
        if manifest.get('package_records') != engine.get('package_records'):
            return None
        runtime = manifest.get('runtime', {})
        if any(runtime.get(k) != engine.get(k) for k in RUNTIME_KEYS):
            return None
        evidence = manifest.get('evidence', {})
        limits = manifest.get('limits', {})
        required = {
            'references': 64, 'arithmetic_rows': 48, 'critical_roots': 18,
            'r_runtime': {'R': '4.6.1', 'mirt': '1.48'},
        }
        if any(evidence.get(k) != v for k, v in required.items()):
            return None
        for name in ('maximum_probability_difference',
                     'maximum_loglik_difference', 'maximum_LR_difference'):
            value, limit = evidence.get(name), limits.get(name)
            if not isinstance(value, (int, float)) or not isinstance(limit, (int, float)) or value > limit:
                return None
        if evidence.get('maximum_kkt_per_person_difference', float('inf')) > limits.get('maximum_kkt_per_person_difference', -1):
            return None
        provenance = manifest.get('ci_provenance', {})
        if not all(provenance.get(k) for k in ('workflow', 'run_id', 'run_attempt', 'source_sha')):
            return None
        if len(str(provenance.get('source_sha',''))) != 40 or len(str(provenance.get('artifact_digest',''))) != 64:
            return None
        return manifest['manifest_id']
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        return None

