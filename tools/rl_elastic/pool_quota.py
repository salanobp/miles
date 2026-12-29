"""Move quota-blocked capacity between tracked pools in the current root generation."""

import json
import os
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
        if current.state == 'PENDING' and current.reason == 'JobHeldUser':
            return 'release', (part['job'],)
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


def retired_held_jobs(state, rows):
    jobs = []
    for job, pool in rows.items():
        tag = pool.comment.split(':')
        if (
            pool.state == 'PENDING' and pool.reason == 'JobHeldUser' and len(tag) == 4
            and tag[0] == 'elastic-pool' and '/' not in tag[1] and tag[1].startswith('roots-')
            and (state / tag[1] / 'retired').exists()
        ):
            jobs.append(job)
    return jobs


def recover_parts(groups, rows, prefix):
    """Find held replacements even when sbatch returned no ID before a timeout."""
    tags = {}
    for job, pool in rows.items():
        if pool.comment.startswith(prefix):
            tags.setdefault(pool.comment, []).append(job)
    observed, redundant = [], []
    for original, group in groups.items():
        for number, part in enumerate(group['parts']):
            candidates = tags.get(f'{prefix}{original}:{number}', [])
            if not candidates:
                continue
            observed.extend(candidates)
            if not group.get('closed') and part['job'] not in candidates:
                part['job'] = next((job for job in candidates if rows[job].state == 'RUNNING'), min(candidates, key=int))
            redundant.extend(job for job in candidates if group.get('closed') == 'rollback' or job != part['job'])
    return observed, redundant


def main(launch, primary, roots, jobfile, pool_name):
    ledger = Path(roots).with_name('pool-quota.json')
    if ledger.with_name('retired').exists():
        return
    jobfile = Path(jobfile)
    ids = set(jobfile.read_text().split())
    output = subprocess.check_output(
        ['squeue', '-h', '-u', str(os.getuid()), '--name', pool_name, '-o', '%i|%T|%r|%C|%q|%l|%k|%E'],
        text=True, timeout=15,
    )
    rows = queue_rows(output)
    late = retired_held_jobs(ledger.parent.parent, rows)
    if late:
        subprocess.run(['scancel', '--ctld', '--state=PENDING', *late])
    slots = pool_slots(jobfile.parent / 'native/pools')
    if ledger.with_name('retired').exists():
        return
    groups = json.loads(ledger.read_text()) if ledger.exists() else {}
    prefix = f'elastic-pool:{ledger.parent.name}:'
    observed, redundant = recover_parts(groups, rows, prefix)
    if observed:
        with jobfile.open('a') as tracked:
            for job in observed:
                if job not in ids:
                    print(job, file=tracked)
        write_groups(ledger, groups)
    if redundant:
        subprocess.run(['scancel', *redundant])
    owned = ids.union(observed).difference(redundant)
    rows = {job: pool for job, pool in rows.items() if job in owned}
    for old, pool in rows.items():
        if quota_blocked(pool) and not pool.comment.startswith('elastic-pool:') and old not in groups:
            groups[old] = pool_parts(int(pool.cpus), pool.qos, pool.walltime)
    for old, group in list(groups.items()):
        if group.get('closed'):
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
                ['bash', str(Path(launch) / 'submit-pools.sh'), primary, roots, *request, f'{prefix}{old}:{number}'],
                stdout=subprocess.PIPE, text=True,
            )
            if result.returncode == 0:
                part['job'] = result.stdout.strip()
                print(f'Pool {old} quota replacement {part["job"]} in {qos}, {request[1]} CPUs, {request[2]} RAM', flush=True)
        elif action == 'release':
            subprocess.run(['scontrol', 'release', *args])
        elif action in ('retire', 'quota'):
            # Only cancel a still pending ID. A racing RUNNING pool is seen on the next poll.
            if action == 'retire':
                group['retiring'] = True
                write_groups(ledger, groups)
            subprocess.run(['scancel', '--ctld', '--state=PENDING', *args])
        elif action in ('rollback', 'done', 'short'):
            if args and subprocess.run(['scancel', *args]).returncode:
                continue
            group['closed'] = action
            if action == 'rollback':
                print(f'Pool {old} quota replacement released, original retained', flush=True)
            elif action == 'short':
                print(f'Pool {old} quota replacements lost capacity after retirement', flush=True)
        else:
            continue
        write_groups(ledger, groups)


if __name__ == '__main__':
    main(*sys.argv[1:])
