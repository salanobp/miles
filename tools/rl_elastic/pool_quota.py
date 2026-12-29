"""Move quota-blocked capacity between tracked pools in the current root generation."""

import json
from collections import namedtuple
from pathlib import Path
import subprocess
import sys
import time

QUOTA_LIMIT = 'QOSMaxCpuPerUserLimit'
QUOTAS = ('cpu_normal', 'cpu_preemptible', 'gpu_preemptible', 'gpu_normal')
Pool = namedtuple('Pool', 'state reason cpus qos walltime comment dependency')


def queue_rows(output):
    return {job: Pool(*fields) for job, *fields in (line.split('|') for line in output.splitlines() if line)}


def pool_slots(directory):
    slots = {}
    for path in directory.glob('*.json'):
        try:
            if time.time() - path.stat().st_mtime < 45:
                state = json.loads(path.read_text())
                if not state['stopping']:
                    slots[path.stem] = state['slots'] - state['quarantined']
        except FileNotFoundError:
            continue
    return slots


def quota_blocked(pool):
    return pool.state == 'PENDING' and pool.reason == QUOTA_LIMIT and pool.dependency in ('', '(null)')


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


def next_change(original, group, rows, slots):
    """Use current scheduler state, including races with the original starting."""
    parts = group['parts']
    old = rows.get(original)
    if (old is None and not group['retiring']) or (old is not None and old.state != 'PENDING'):
        return 'rollback', tuple(p['job'] for p in parts if p['job'] in rows)
    if all(
        p['job'] in rows and rows[p['job']].state == 'RUNNING' and slots.get(p['job'], 0) >= requested_slots(p['cpus'])
        for p in parts
    ):
        return ('done', ()) if old is None else ('retire', (original,))
    short = False
    for number, part in enumerate(parts):
        current = rows.get(part['job'])
        if current is None:
            if not part['quotas']:
                if old is None:
                    short = True
                    continue
                return 'rollback', tuple(p['job'] for p in parts if p['job'] in rows)
            return 'submit', (number, part['quotas'][0])
        if quota_blocked(current):
            # Keep its ID until Slurm shows it left the queue. It could have started meanwhile.
            return 'quota', (part['job'],)
    return ('short' if short else 'wait'), ()


def requested_slots(cpus):
    return min(48, cpus // 2 - 4)


def replacement_request(group, number, qos):
    cpus = group['parts'][number]['cpus']
    slots = requested_slots(cpus)
    return qos, str(cpus), f'{16 + 8 * slots}G', group['walltime']


def write_groups(ledger, groups):
    temporary = ledger.with_suffix('.tmp')
    temporary.write_text(json.dumps(groups))
    temporary.replace(ledger)


def main(launch, primary, roots, jobfile):
    ids = Path(jobfile).read_text().split()
    if not ids:
        return
    output = subprocess.check_output(
        ['squeue', '-h', '-j', ','.join(ids), '-o', '%i|%T|%r|%C|%q|%l|%k|%E'],
        text=True, timeout=15,
    )
    rows = queue_rows(output)
    slots = pool_slots(Path(jobfile).parent / 'native/pools')
    ledger = Path(roots).with_name('pool-quota.json')
    groups = json.loads(ledger.read_text()) if ledger.exists() else {}
    for old, pool in rows.items():
        if quota_blocked(pool) and pool.comment != 'elastic-pool-replacement':
            if old not in groups:
                groups[old] = pool_parts(int(pool.cpus), pool.qos, pool.walltime)
    for old, group in list(groups.items()):
        if group is None:
            continue
        action, args = next_change(old, group, rows, slots)
        if action == 'submit':
            number, qos = args
            part = group['parts'][number]
            part['quotas'].pop(0)
            part['job'] = None
            # The supervisor may time out even while Slurm is handling the submission.
            write_groups(ledger, groups)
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
            if action == 'retire':
                group['retiring'] = True
                write_groups(ledger, groups)
            subprocess.run(['scancel', '--ctld', '--state=PENDING', *args])
        elif action in ('rollback', 'done', 'short'):
            if args and subprocess.run(['scancel', *args]).returncode:
                continue
            groups[old] = None
            if action == 'rollback':
                print(f'Pool {old} quota replacement released, original retained', flush=True)
            elif action == 'short':
                print(f'Pool {old} quota replacements lost capacity after retirement', flush=True)
        else:
            continue
        write_groups(ledger, groups)


if __name__ == '__main__':
    main(*sys.argv[1:])
