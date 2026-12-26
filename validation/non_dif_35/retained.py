"""Owner-authorized single deterministic comparison on retained X/Y points only."""
import hashlib
import json
from .meter import OUT, check, run

LOCK={
    OUT/'C3_3PL_ML_X/native.json':'73cb68199bf51a88f0c93231fa7364e4c8bbae3af63f318838ed84c7855792d7',
    OUT/'C3_3PL_ML_Y/native.json':'6deef2e550d3071c7ee6357cd6eb03c971d457575dd56dd60f794508051dc9f5',
    OUT/'C3_link/link.log':'50c064e0c50f68625a95f8f6b50cd378ba73771dc07144e690ef3a600941f172',
    OUT.parents[1]/'validation/mega_scientific_closure/link_reference.R':
        '14bfb3f1104ea800f5f6f7d19e29e1c4a23a3da44f759b95600ce8b650d6e775',
    OUT.parents[1]/'validation/mega_scientific_closure/link_kernel.py':
        '39d876f7abb8ea0f59fd9a0622cc589297d60fd5bc9dc5a6b9c345843e296554',
}


def verify():
    check()
    for path,sha in LOCK.items():
        if hashlib.sha256(path.read_bytes()).hexdigest()!=sha:
            raise ValueError(path)
    for side in ('X','Y'):
        d=OUT/f'C3_3PL_ML_{side}'
        for check_file in ('native','counts','gaps','reference'):
            if not json.loads((d/f'{check_file}.json').read_text())['passed']:
                raise ValueError(check_file)
    for role,seconds in [('link',30),('linkR',75),('linkcheck',20)]:
        if not run('C3_retained',seconds,role):
            raise SystemExit(role)


if __name__=='__main__':
    verify()
