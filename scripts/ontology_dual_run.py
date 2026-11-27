"""Run the paired condition-gate and shared-attribute experiments."""
import argparse
import shlex
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if Path('/tmp/ontoresponse-artifact-deps').is_dir():
    sys.path.append('/tmp/ontoresponse-artifact-deps')

from ontoresponse.common import atomic_json
from scripts.acoustic_concept.dual_inputs import OUT


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('stage', choices=('prepare','smoke','train','evaluate','report','development-report'))
    args = parser.parse_args()
    if args.stage == 'prepare':
        from scripts.acoustic_concept.dual_inputs import prepare as run
    elif args.stage=='development-report':
        from scripts.acoustic_concept.dual_report import development_report as run
    elif args.stage in ('smoke','train'):
        from scripts.acoustic_concept import dual_train
        run = getattr(dual_train, args.stage)
    else:
        from scripts.acoustic_concept import dual_eval
        run = getattr(dual_eval, args.stage)
    started = time.time()
    record = dict(started=started,command=shlex.join([sys.executable,*sys.argv]))
    try:
        run()
    except BaseException as exc:
        record.update(exit_code=1,error=repr(exc))
        raise
    else:
        record.update(exit_code=0)
    finally:
        atomic_json(OUT/'logs'/f'{args.stage}-{int(started)}.json',dict(record,seconds=time.time()-started))


if __name__ == '__main__':
    main()
