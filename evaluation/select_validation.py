"""Audit a complete validation campaign and choose a model without test scores.

This is deliberately independent of the training code so existing model
checkpoints keep their original source signatures.
"""
import argparse
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path
import math


METHOD = 'geounet'
REFERENCE = 'rbf'
# These options differ across runs by construction, or do not affect training.
VARY = {'architecture', 'base_method', 'seed', 'output', 'manifest', 'autzen',
        'resume', 'tensorboard', 'train_only', 'evaluate_only', 'evaluation_split'}


def audit(reports, architectures, bases, seeds):
    """Return a deterministic ranking from a complete, matched factorial design.

    Pool pixel exposures within region/pattern/fraction, then average the
    per-configuration MAEs across seeds, configurations and regions equally.
    No pixel-level confidence interval or significance claim is made.
    """
    expected = set(itertools.product(architectures, bases, seeds))
    if not expected or any(len(set(xs)) != len(xs) for xs in (architectures, bases, seeds)):
        raise ValueError('Campaign factors must be nonempty and unique')
    seen, signatures, reference = set(), set(), None
    pooled = defaultdict(lambda: [0., 0])
    comparable = None
    for report in reports:
        if report.get('evaluation_split') != 'val':
            raise ValueError('Only validation reports are permitted')
        config = report['config']
        run = (config['architecture'], config['base_method'], config['seed'])
        if run not in expected or run in seen:
            raise ValueError(f'Unexpected or duplicate run: {run}')
        seen.add(run)
        signature = report.get('signature')
        if not isinstance(signature, str) or not signature or signature in signatures:
            raise ValueError('Missing or duplicated run signature')
        signatures.add(signature)
        identity = dict(config={k: v for k,v in config.items() if k not in VARY},
                        provenance=report['data_provenance'], kind=report['data_kind'],
                        splits=report['split_tiles'], regions=report['site_regions'])
        if comparable is None:
            comparable = identity
        elif identity != comparable:
            raise ValueError('Reports use different fixed settings, data, or splits')
        rows = {}
        for row in report['results']:
            if row['method'] not in (METHOD, REFERENCE):
                continue
            key = (row['tile'], row['pattern'], row['keep'], row['repeat'], row['method'])
            if key in rows or not isinstance(row['n'], int) or row['n'] <= 0 or not math.isfinite(row['mae_m']) or row['mae_m'] < 0:
                raise ValueError(f'Duplicate or invalid result: {key}')
            rows[key] = (row['n'], row['mae_m'])
        wanted = set(itertools.product(report['split_tiles']['val'], config['patterns'],
                                       config['keeps'], range(config['repeats']), (METHOD, REFERENCE)))
        if not wanted or set(rows) != wanted:
            raise ValueError(f'Incomplete or unexpected validation exposures: {run}')
        base_rows = {k: v for k,v in rows.items() if k[-1] == REFERENCE}
        if reference is None:
            reference = base_rows
        elif set(reference) != set(base_rows) or any(
            reference[k][0] != v[0] or not math.isclose(reference[k][1], v[1], rel_tol=1e-6, abs_tol=1e-8)
            for k,v in base_rows.items()
        ):
            raise ValueError('RBF controls differ; masks or preprocessing may not match')
        for (tile, pattern, keep, repeat, method), (n, mae) in rows.items():
            if method == METHOD and n != rows[(tile,pattern,keep,repeat,REFERENCE)][0]:
                raise ValueError('Candidate and RBF score different cell counts')
            site = tile.rsplit(':', 2)[0]
            region = report['site_regions'].get(site, site)
            group = (*run, region, pattern, keep, method)
            pooled[group][0] += n * mae
            pooled[group][1] += n
    if seen != expected:
        raise ValueError(f'Missing campaign runs: {sorted(expected - seen)}')
    groups = defaultdict(list)
    for (arch, base, seed, region, pattern, keep, method), (total, n) in pooled.items():
        groups[arch, base, region, pattern, keep, method].append(total/n)
    across = defaultdict(list)
    for (arch, base, region, pattern, keep, method), values in groups.items():
        across[arch, base, method].append(sum(values)/len(values))
    ranking = []
    for arch, base in itertools.product(architectures, bases):
        network = across[arch, base, METHOD]
        baseline = across[arch, base, REFERENCE]
        ranking.append(dict(architecture=arch, base_method=base,
                            equal_region_config_mae_m=sum(network)/len(network),
                            rbf_mae_m=sum(baseline)/len(baseline),
                            gain_over_rbf_m=(sum(baseline)-sum(network))/len(network)))
    ranking.sort(key=lambda r: (r['equal_region_config_mae_m'], r['architecture'], r['base_method']))
    return dict(data_kind=comparable['kind'], evaluation_split='val',
                objective='equal-region/configuration MAE, averaged across seeds',
                seeds=sorted(seeds), runs=len(seen), regions=len({k[3] for k in pooled}),
                ranking=ranking, selected=ranking[0],
                run_signatures=sorted(signatures),
                warning='Validation selection only; not evidence of generalization to unseen sites.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('reports', type=Path, nargs='+')
    p.add_argument('--architectures', nargs='+', required=True)
    p.add_argument('--bases', nargs='+', required=True)
    p.add_argument('--seeds', type=int, nargs='+', required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    payloads = [path.read_bytes() for path in args.reports]
    result = audit([json.loads(payload) for payload in payloads],
                   args.architectures, args.bases, args.seeds)
    result['report_sha256'] = sorted(hashlib.sha256(payload).hexdigest() for payload in payloads)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(result, indent=2, sort_keys=True) + '\n'
    if args.output.exists() and args.output.read_text() != serialized:
        raise FileExistsError('Refusing to overwrite an existing different selection')
    args.output.write_text(serialized)
    print(serialized)


if __name__ == '__main__':
    main()
