"""Report all attempted runs and screen seed stability, without dropping cases."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess


def summarize(root):
    protocol = json.loads((root / 'pilot.json').read_text())
    accounting = {}
    launch_path = root / 'launch.json'
    if launch_path.exists():
        launch = json.loads(launch_path.read_text())
        job_ids = [launch['production_job_id'], *launch.get('recovery_job_ids', [])]
        for job_id in map(str, job_ids):
            result = subprocess.run(['sacct', '-j', job_id, '-X', '--format=JobID%80,State%40,ExitCode', '--parsable2', '--noheader'], capture_output=True, text=True, check=True)
            for line in result.stdout.splitlines():
                job, state, code = line.strip().split('|')[:3]
                if job.startswith(job_id + '_') and job.rsplit('_', 1)[1].isdigit():
                    index = int(job.rsplit('_', 1)[1])
                    if state == 'PENDING' and index in accounting:
                        accounting[index]['retry_scheduled'] = job
                    else:
                        accounting[index] = dict(job=job, state=state, exit_code=code)
    rows, groups = [], {}
    for index, task in enumerate(protocol['tasks']):
        out = root / 'runs' / task['event'] / task['cls'] / f"seed{task['seed']}"
        status_path = out / 'pilot_status.json'
        status = json.loads(status_path.read_text()) if status_path.exists() else {'state': 'not_started'}
        row = {**task, **status, 'output': str(out)}
        if index in accounting:
            row['slurm'] = accounting[index]
            scheduler_state = accounting[index]['state'].split()[0].rstrip('+')
            if scheduler_state in {'FAILED', 'TIMEOUT', 'OUT_OF_MEMORY', 'CANCELLED', 'NODE_FAIL', 'PREEMPTED'}:
                row['state'] = 'failed'
            elif scheduler_state == 'COMPLETED' and row['state'] != 'complete':
                row['state'] = 'incomplete_output'
        if (out / 'result.json').exists():
            result = json.loads((out / 'result.json').read_text())
            row['logZ'] = {m: result['logZ_' + m] for m in ('signal', 'glitch', 'noise')}
            row['uncertainty'] = result['evidence_uncertainty']
            row['log_odds'] = result['log_bayeswave_signal_glitch_or_noise']
            row['log_odds_uncertainty'] = result['log_bayeswave_signal_glitch_or_noise_uncertainty']
        rows.append(row)
        groups.setdefault((task['event'], task['cls']), []).append(row)
    screens = []
    for (event, cls), seeds in groups.items():
        complete = [s for s in seeds if s['state'] == 'complete' and 'logZ' in s]
        screen = dict(event=event, cls=cls, complete_seeds=len(complete), passed_seed_screen=False, convergence_validated=False)
        if len(complete) == 3:
            vals = [s['log_odds'] for s in complete]
            errs = [s['log_odds_uncertainty'] for s in complete]
            mean = sum(v / e**2 for v, e in zip(vals, errs)) / sum(1 / e**2 for e in errs)
            chi2 = sum(((v - mean) / e)**2 for v, e in zip(vals, errs)) / 2
            spread = max(vals) - min(vals)
            screen.update(log_odds_median=statistics.median(vals), log_odds_range=spread, max_reported_odds_error=max(errs), reduced_chi2=chi2,
                logZ_ranges={m: max(s['logZ'][m] for s in complete) - min(s['logZ'][m] for s in complete) for m in ('signal', 'glitch', 'noise')},
                passed_seed_screen=bool(spread <= 5 and max(errs) <= 2 and chi2 <= 3))
        screens.append(screen)
    counts = {s: sum(r['state'] == s for r in rows) for s in sorted(set(r['state'] for r in rows))}
    report = dict(planned_realizations=len(rows), counts=counts, cases=screens, runs=rows,
        seed_screen='Precision screen: odds range <=5 nats, reported odds errors <=2 nats, reduced chi-square <=3. Also inspect individual logZ and TI ladders; independent seeds can share bias.',
        expansion_authorized=False, decision='Review pilot and targeted longer-chain/temperature-ladder checks before full cohort')
    target = root / 'status.json'
    target.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print(json.dumps(dict(planned=len(rows), counts=counts, three_seed_cases=sum(s['complete_seeds'] == 3 for s in screens), passed_seed_screen=sum(s['passed_seed_screen'] for s in screens)), indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    summarize(p.parse_args().root)
