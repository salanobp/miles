"""Move quota-blocked capacity between tracked pools in the current root generation."""

import json
from collections import namedtuple
from pathlib import Path
import subprocess
import sys

QUOTA_LIMIT = 'QOSMaxCpuPerUserLimit'
QUOTAS = ('cpu_normal', 'cpu_preemptible', 'gpu_preemptible', 'gpu_normal')
Pool = namedtuple('Pool', 'state reason cpus qos walltime comment')


def queue_rows(output):
    return {job: Pool(*fields) for job, *fields in (line.split('|') for line in output.splitlines() if line)}


def pool_parts(cpus, qos, walltime):
    if cpus >= 40:
        left = 56 if cpus >= 88 else 24
        sizes = (left, cpus + 8 - left)
    else:
        sizes = (cpus,)
    quotas = tuple(dict.fromkeys((qos, *QUOTAS))) if len(sizes) == 2 else tuple(q for q in QUOTAS if q != qos)
    return {
        'parts': [{'cpus': size, 'quotas': list(quotas), 'job': None} for size in sizes],
        'walltime': walltime,
        'retiring': False,
    }


def next_change(original, group, rows):
    """Use current scheduler state, including races with the original starting."""
    parts = group['parts']
    old = rows.get(original)
    if old is None and group['retiring']:
        return 'done', ()
    if old is None or old.state != 'PENDING':
        return 'rollback', tuple(p['job'] for p in parts if p['job'] in rows)
    if all(p['job'] in rows and rows[p['job']].state == 'RUNNING' for p in parts):
        return 'retire', (original,)
    for number, part in enumerate(parts):
        current = rows.get(part['job'])
        if current is None:
            if not part['quotas']:
                return 'rollback', tuple(p['job'] for p in parts if p['job'] in rows)
            return 'submit', (number, part['quotas'][0])
        if current.state == 'PENDING' and current.reason == QUOTA_LIMIT:
            # Keep its ID until Slurm shows it left the queue. It could have started meanwhile.
            return 'quota', (part['job'],)
    return 'wait', ()


def replacement_request(group, number, qos):
    cpus = group['parts'][number]['cpus']
    slots = min(48, cpus // 2 - 4)
    return qos, str(cpus), f'{16 + 8 * slots}G', group['walltime']


def main(launch, primary, roots, jobfile):
    ids = Path(jobfile).read_text().split()
    if not ids:
        return
    output = subprocess.check_output(
        ['squeue', '-h', '-j', ','.join(ids), '-o', '%i|%T|%r|%C|%q|%l|%k'],
        text=True, timeout=15,
    )
    rows = queue_rows(output)
    ledger = Path(roots).with_name('pool-quota.json')
    groups = json.loads(ledger.read_text()) if ledger.exists() else {}
    for old, pool in rows.items():
        if pool.state == 'PENDING' and pool.reason == QUOTA_LIMIT and pool.comment != 'elastic-pool-replacement':
            if old not in groups:
                groups[old] = pool_parts(int(pool.cpus), pool.qos, pool.walltime)
    for old, group in list(groups.items()):
        if group is None:
            continue
        action, args = next_change(old, group, rows)
        if action == 'submit':
            number, qos = args
            part = group['parts'][number]
            part['quotas'].pop(0)
            part['job'] = None
            request = replacement_request(group, number, qos)
            result = subprocess.run(
                ['bash', str(Path(launch) / 'submit-pools.sh'), primary, roots, *request],
                stdout=subprocess.PIPE, text=True,
            )
            if result.returncode == 0:
                part['job'] = result.stdout.strip()
                print(f'Pool {old} quota replacement {part["job"]} in {qos}, {request[1]} CPUs, {request[2]} RAM', flush=True)
        elif action in ('retire', 'quota'):
            # Only cancel a still pending ID. A racing RUNNING pool is seen on the next poll.
            if subprocess.run(['scancel', '--ctld', '--state=PENDING', *args]).returncode == 0 and action == 'retire':
                group['retiring'] = True
        elif action in ('rollback', 'done'):
            if args and subprocess.run(['scancel', *args]).returncode:
                continue
            groups[old] = None
            if action == 'rollback':
                print(f'Pool {old} quota replacement released, original retained', flush=True)
        else:
            continue
        temporary = ledger.with_suffix('.tmp')
        temporary.write_text(json.dumps(groups))
        temporary.replace(ledger)


if __name__ == '__main__':
    main(*sys.argv[1:])
