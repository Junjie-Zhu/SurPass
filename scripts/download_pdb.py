"""Freeze a protein-containing PDB entry list and resume validated mmCIF downloads.

Default: 1000 protein-containing X-ray/EM entries with resolution <5 Å,
at most 10000 residues/100000 atoms per deposited model and candidate assembly.
Use --limit 0 for all matches,
--ids for a fixed entry list, or an existing mirror with the preparation script.
Optional --prepare-output runs AtomWorks preprocessing after downloads complete.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import gzip
import hashlib
from http.client import IncompleteRead
import json
from pathlib import Path
import random
import re
import shutil
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import uuid

from src.utils.progress import tqdm

from src.data.quality import DEFAULT_MAX_ENTRY_RESIDUES, DEFAULT_MAX_ENTRY_ATOMS

SEARCH_URL = 'https://search.rcsb.org/rcsbsearch/v2/query'
DOWNLOAD_URL = 'https://files.rcsb.org/download/{identifier}.cif.gz'
SELECTION_FILTERS = {
    'experiment_methods': ['X-RAY DIFFRACTION', 'ELECTRON MICROSCOPY'],
    'resolution_angstrom': {'operator': 'less', 'value': 5.0},
    'protein_filter': 'polymer_entity_count_protein > 0',
    'max_entry_residues': DEFAULT_MAX_ENTRY_RESIDUES,
    'max_entry_atoms': DEFAULT_MAX_ENTRY_ATOMS,
}


def selection_filters(max_entry_residues=DEFAULT_MAX_ENTRY_RESIDUES, max_entry_atoms=DEFAULT_MAX_ENTRY_ATOMS):
    return {**SELECTION_FILTERS, 'max_entry_residues': max_entry_residues, 'max_entry_atoms': max_entry_atoms}


def normalize_id(value):
    value = value.strip()
    if not re.fullmatch(r'(?:[0-9][A-Za-z0-9]{3}|pdb_[A-Za-z0-9]{8})', value, flags=re.IGNORECASE):
        raise ValueError(f'Invalid PDB entry ID: {value!r}')
    return value.upper() if len(value) == 4 else value.lower()


class Downloader:
    def __init__(self, retries=5, timeout=120, requests_per_second=2.):
        self.retries, self.timeout = retries, timeout
        self.interval = 1 / requests_per_second
        self.lock, self.next_request = threading.Lock(), 0.

    def request(self, url, data=None):
        for attempt in range(self.retries + 1):
            with self.lock:
                delay = max(0., self.next_request - time.monotonic())
                self.next_request = max(self.next_request, time.monotonic()) + self.interval
            if delay:
                time.sleep(delay)
            request = Request(url, data=data, headers={'User-Agent': 'SurPass-PDB-trial/0.3', 'Content-Type': 'application/json'})
            try:
                return urlopen(request, timeout=self.timeout)
            except HTTPError as error:
                if error.code not in {429, 500, 502, 503, 504} or attempt == self.retries:
                    raise
                retry_after = error.headers.get('Retry-After', '')
                delay = float(retry_after) if retry_after.isdigit() else min(60., 2 ** attempt + random.random())
            except (URLError, TimeoutError, OSError):
                if attempt == self.retries:
                    raise
                delay = min(60., 2 ** attempt + random.random())
            time.sleep(delay)
        raise RuntimeError('Unreachable request retry state')


def selection_query(max_entry_residues=DEFAULT_MAX_ENTRY_RESIDUES, max_entry_atoms=DEFAULT_MAX_ENTRY_ATOMS):
    """IDPFold2-style experiment/resolution selection, with a strict <5 Å cutoff."""
    def term(attribute, operator, value):
        return {'type': 'terminal', 'service': 'text', 'parameters': {
            'attribute': attribute, 'operator': operator, 'value': value}}
    return {'type': 'group', 'logical_operator': 'and', 'nodes': [
        term('rcsb_entry_info.polymer_entity_count_protein', 'greater', 0),
        term('exptl.method', 'in', SELECTION_FILTERS['experiment_methods']),
        term('rcsb_entry_info.resolution_combined', 'less', 5.0),
        term('rcsb_entry_info.resolution_combined', 'greater', 0.0),
        term('rcsb_entry_info.structure_determination_methodology', 'exact_match', 'experimental'),
        term('rcsb_entry_info.deposited_polymer_monomer_count', 'less_or_equal', max_entry_residues),
        term('rcsb_entry_info.deposited_atom_count', 'less_or_equal', max_entry_atoms),
        term('rcsb_assembly_info.polymer_monomer_count', 'less_or_equal', max_entry_residues),
        term('rcsb_assembly_info.atom_count', 'less_or_equal', max_entry_atoms),
    ]}


def _search_query_ids(client, query, limit):
    identifiers, start = [], 0
    while True:
        page_size = min(1000, limit - len(identifiers)) if limit else 1000
        payload = {'query': query, 'return_type': 'entry', 'request_options': {
            'paginate': {'start': start, 'rows': page_size}, 'results_content_type': ['experimental'],
            'sort': [{'sort_by': 'rcsb_accession_info.initial_release_date', 'direction': 'desc'}]}}
        with client.request(SEARCH_URL, json.dumps(payload).encode()) as response:
            if getattr(response, 'status', 200) == 204:
                break
            result = json.load(response)
        page = [normalize_id(x['identifier']) for x in result.get('result_set', [])]
        if not page:
            break
        identifiers.extend(page)
        start += len(page)
        if (limit and len(identifiers) >= limit) or start >= result.get('total_count', start):
            break
    return list(dict.fromkeys(identifiers))


def search_ids(client, limit=1000, requested=None, max_entry_residues=DEFAULT_MAX_ENTRY_RESIDUES,
               max_entry_atoms=DEFAULT_MAX_ENTRY_ATOMS):
    query = selection_query(max_entry_residues, max_entry_atoms)
    if requested is None:
        return _search_query_ids(client, query, limit)
    # Explicit lists obey exactly the same filters; preserve their original order.
    identifiers = []
    for start in range(0, len(requested), 500):
        chunk = requested[start:start + 500]
        restricted = {**query, 'nodes': [*query['nodes'], {
            'type': 'terminal', 'service': 'text', 'parameters': {
                'attribute': 'rcsb_id', 'operator': 'in', 'value': chunk}}]}
        eligible = set(_search_query_ids(client, restricted, 0))
        identifiers.extend(key for key in chunk if key in eligible)
        if limit and len(identifiers) >= limit:
            return identifiers[:limit]
    return identifiers


def validate_gzip_cif(path):
    with gzip.open(path, 'rb') as handle:
        prefix = handle.read(4096)
        if not prefix.lstrip().startswith(b'data_'):
            raise ValueError(f'{path}: response is not a gzipped mmCIF data block')
        while handle.read(1024 * 1024):
            pass  # Read through gzip CRC, catching truncated downloads.
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def download_one(identifier, output, client, existing=None, verify_existing=False):
    relative = Path(identifier.lower()[1:3]) / f'{identifier.lower()}.cif.gz'
    destination = Path(output) / relative
    url = DOWNLOAD_URL.format(identifier=identifier)
    if destination.exists():
        if existing and not verify_existing and existing.get('bytes') == destination.stat().st_size:
            return {**existing, 'status': 'reused'}
        try:
            digest = validate_gzip_cif(destination)
            return dict(id=identifier, path=str(relative), url=url, bytes=destination.stat().st_size,
                        sha256=digest, status='reused')
        except (OSError, EOFError, ValueError):
            pass
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + '.' + uuid.uuid4().hex + '.part')
    try:
        # Retry truncated body/gzip failures as well as connection/status failures.
        for attempt in range(client.retries + 1):
            try:
                with client.request(url) as response, temporary.open('wb') as handle:
                    shutil.copyfileobj(response, handle, length=1024 * 1024)
                digest = validate_gzip_cif(temporary)
                temporary.replace(destination)
                return dict(id=identifier, path=str(relative), url=url, bytes=destination.stat().st_size,
                            sha256=digest, status='downloaded')
            except (HTTPError, URLError):
                raise  # request() already exhausted status/connection retries.
            except (OSError, EOFError, ValueError, IncompleteRead):
                if attempt == client.retries:
                    raise
                time.sleep(min(60., 2 ** attempt))
    finally:
        temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--ids', type=Path, help='One PDB ID per line; same experiment/resolution filters apply; # comments allowed')
    parser.add_argument('--limit', type=int, default=1000, help='0=all protein-containing X-ray/EM entries with resolution <5 Å')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--requests-per-second', type=float, default=2.)
    parser.add_argument('--retries', type=int, default=5)
    parser.add_argument('--timeout', type=int, default=120)
    parser.add_argument('--refresh-selection', action='store_true')
    parser.add_argument('--verify-existing', action='store_true')
    parser.add_argument('--prepare-output', type=Path)
    parser.add_argument('--prepare-workers', type=int, default=8)
    parser.add_argument('--cache-format', choices=['npy', 'npz'], default='npy')
    parser.add_argument('--max-entry-residues', type=int, default=DEFAULT_MAX_ENTRY_RESIDUES,
                        help='Maximum total polymer residues per deposited model/candidate assembly (default: 10000)')
    parser.add_argument('--max-entry-atoms', type=int, default=DEFAULT_MAX_ENTRY_ATOMS,
                        help='Maximum atoms per deposited model/candidate assembly (default: 100000)')
    args = parser.parse_args(argv)
    if min(args.workers, args.requests_per_second, args.timeout, args.prepare_workers) <= 0 or min(args.limit, args.retries) < 0:
        parser.error('Invalid worker/rate/timeout/limit/retry setting')
    if min(args.max_entry_residues, args.max_entry_atoms) < 1:
        parser.error('Entry residue/atom caps must be positive')
    filters = selection_filters(args.max_entry_residues, args.max_entry_atoms)
    args.output.mkdir(parents=True, exist_ok=True)
    snapshot = args.output / 'selection.json'
    client = Downloader(args.retries, args.timeout, args.requests_per_second)
    requested = None
    if args.ids:
        requested = list(dict.fromkeys(normalize_id(line.split('#')[0]) for line in args.ids.read_text().splitlines()
                                       if line.split('#')[0].strip()))
    if snapshot.exists() and not args.refresh_selection:
        selection = json.loads(snapshot.read_text())
        if (selection['limit'] != args.limit or selection['input_ids'] != requested
                or selection.get('filters') != filters):
            raise ValueError('Selection options or experiment/resolution/size filters changed; choose another output directory or --refresh-selection')
        identifiers = selection['ids']
    else:
        identifiers = search_ids(client, args.limit, requested, args.max_entry_residues, args.max_entry_atoms)
        if not identifiers:
            raise ValueError('No protein-containing X-ray/EM entries with resolution <5 Å selected')
        selection = dict(ids=identifiers, input_ids=requested, limit=args.limit,
                         selected_at=datetime.now(timezone.utc).isoformat(),
                         protein_filter='polymer_entity_count_protein > 0', chain_count_filter=None,
                         filters=filters)
        snapshot.write_text(json.dumps(selection, indent=2) + '\n')
        (args.output / 'selected_ids.txt').write_text('\n'.join(identifiers) + '\n')
    log = args.output / 'downloads.jsonl'
    existing = {}
    if log.exists():
        for line in log.read_text().splitlines():
            row = json.loads(line)
            if row.get('status') in {'reused', 'downloaded'}:
                existing[row['id']] = row
    errors = []
    with ThreadPoolExecutor(args.workers) as pool, log.open('a') as handle:
        futures = {pool.submit(download_one, key, args.output, client, existing.get(key), args.verify_existing): key for key in identifiers}
        for future in tqdm(as_completed(futures), total=len(futures), desc='PDB mmCIF downloads'):
            try:
                row = future.result()
            except Exception as error:
                row = dict(id=futures[future], status='failed', error=f'{type(error).__name__}: {error}')
                errors.append(row)
            handle.write(json.dumps(row) + '\n')
            handle.flush()
    (args.output / 'download_errors.json').write_text(json.dumps(errors, indent=2) + '\n')
    if errors:
        raise SystemExit(f'{len(errors)} downloads failed; rerun the same command to retry. See {log}')
    if args.prepare_output:
        from scripts.prepare_dataset import main as prepare
        prepare(['--input', str(args.output), '--output', str(args.prepare_output), '--workers', str(args.prepare_workers),
                 '--cache-format', args.cache_format, '--max-entry-residues', str(args.max_entry_residues),
                 '--max-entry-atoms', str(args.max_entry_atoms)])
    print(f'{len(identifiers)} PDB entries available under {args.output}')


if __name__ == '__main__':
    main()
