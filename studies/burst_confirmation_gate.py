"""Require independent-seed/higher-live-point agreement before final expansion."""
import argparse,json,math
from pathlib import Path
import numpy as np


def gate(root):
    plan=json.loads((root/'cohort.json').read_text());checks=[];issues=[]
    protocol_path=root/'reference_protocol.json'
    protocol=json.loads(protocol_path.read_text()) if protocol_path.exists() else plan
    for i in protocol['reference_group_indices']:
        event=plan['events'][i]
        for category in plan['classes']:
            case=event['id']+'_'+category
            files=[root/'analysis/pca'/f'{case}.json',root/'reference/analysis/pca'/f'{case}.json',root/'snr'/f'{case}.json']
            if not all(p.exists() for p in files):issues.append(dict(case=case,reason='Missing primary/reference/SNR result'));continue
            a,b,s=[json.loads(p.read_text()) for p in files]
            if not all(r.get('complete') and r.get('all_term_checks_passed') for r in (a,b)):
                issues.append(dict(case=case,reason='Primary or reference failed numerical screen'));continue
            assert s['direct_snr_error']<.01 and max(s['single_detector_direct_snr_error'].values())<.01
            for term in a['terms']:
                pa,pb=a['terms'][term],b['terms'][term]
                assert all(x['seed']!=y['seed'] for x in pa for y in pb)
                delta=abs(np.mean([r['logZ'] for r in pa])-np.mean([r['logZ'] for r in pb]))
                err=.5*math.sqrt(sum(r['error']**2 for r in pa+pb))
                tolerance=max(.5,3*err)
                item=dict(case=case,term=term,delta=float(delta),tolerance=tolerance,passed=bool(delta<=tolerance))
                checks.append(item)
                if not item['passed']:issues.append(item)
    passed=len(checks)==60 and not issues
    result=dict(passed=passed,checked_terms=len(checks),expected_terms=60,issues=issues,checks=checks,
        reference_group_indices=protocol['reference_group_indices'],
        scope='Independent seeds and increased live points plus direct projection audits; not proof against shared model/numerical bias')
    (root/'reference_gate.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(passed=passed,checked_terms=len(checks),issues=issues),indent=2))
    if not passed:raise SystemExit(1)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);gate(p.parse_args().root)
