"""Exit nonzero until all frozen smoke inputs/results pass their declared gates."""
import argparse
import json
from roc_campaign import OUT


def check(stage):
    plan=json.loads((OUT/'cohort.json').read_text()); problems=[]
    for index in plan['smoke_indices']:
        e=plan['events'][index]
        manifest=OUT/'data'/e['id']/'manifest.json'
        if not manifest.exists():
            problems.append(e['id']+': input unavailable')
            continue
        if stage=='rank':
            for model in ['pca','vae']:
                for category in plan['classes']:
                    path=OUT/'analysis'/model/f"{e['id']}_{category}.json"
                    row=json.loads(path.read_text()) if path.exists() else {}
                    if not row.get('complete') or not row.get('all_term_checks_passed'):
                        problems.append(f"{e['id']} {category} {model}: incomplete or failed gate")
    print(json.dumps(dict(stage=stage,passed=not problems,problems=problems),indent=2))
    return not problems


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['prepare','rank'])
    raise SystemExit(0 if check(p.parse_args().stage) else 1)
