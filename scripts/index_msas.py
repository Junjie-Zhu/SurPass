"""Index local A3Ms by query-sequence SHA256, independent of search-tool filenames."""

import argparse
import gzip
import json
from pathlib import Path

from src.data.sequence import clean_sequence, read_fasta, sequence_key


def query_sequence(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    chunks, started = [], False
    with opener(path, 'rt') as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            if line.startswith('>'):
                if started:
                    break
                started = True
            elif started:
                chunks.append(''.join(c for c in line if not c.islower() and c not in '-.'))
    return clean_sequence(''.join(chunks))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fasta', type=Path, required=True)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    wanted = {sequence_key(s) for chains in read_fasta(args.fasta).values() for s in chains}
    matches, errors = {}, []
    for path in sorted(args.input.rglob('*')):
        if not path.is_file() or not path.name.endswith(('.a3m', '.a3m.gz')):
            continue
        try:
            key = sequence_key(query_sequence(path))
            if key in wanted and (key not in matches or path.stat().st_size > matches[key].stat().st_size):
                matches[key] = path
        except Exception as error:
            errors.append(dict(path=str(path), error=str(error)))
    args.output.mkdir(parents=True, exist_ok=True)
    for key, path in matches.items():
        destination = args.output / f"{key}.a3m{'.gz' if path.name.endswith('.gz') else ''}"
        if destination.resolve() == path.resolve():
            continue
        if destination.exists() or destination.is_symlink():
            if destination.resolve() != path.resolve():
                raise ValueError(f'{destination} points to a different MSA; use a fresh output directory')
            continue
        destination.symlink_to(path.resolve())
    report = dict(matched=len(matches), required=len(wanted), missing=sorted(wanted - matches.keys()), errors=errors)
    (args.output / 'msa_index.json').write_text(json.dumps(report, indent=2) + '\n')
    if report['missing']:
        raise SystemExit(f"Missing {len(report['missing'])} query MSAs; see {args.output / 'msa_index.json'}")
    print(f'Indexed {len(matches)} query MSAs in {args.output}')


if __name__ == '__main__':
    main()
