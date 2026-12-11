"""Prepare the two Top-K datasets and verify their fixed candidate files."""

import argparse
from array import array
from ast import literal_eval
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RECHORUS = 'c164ec4303cc20ddcfbd1b57de366a481811d1e5'
MIND_RELEASE = '2115068f457b577f93a268fffe22373e45727d89'
MIND_FILES = ('MINDlarge_train.zip', 'MINDlarge_dev.zip')
MIND_SHA256 = {
    'MINDlarge_train.zip': '7e7da0ecc45db1d8769eebf92301675e7af443b0d5266ac12b6e102bb8399233',
    'MINDlarge_dev.zip': '67b0437b48b6baee5655b6063a56d29edbcc92308fc0140555b0ae27263cf9e9',
}
GROCERY = 'Grocery_and_Gourmet_Food'
GROCERY_SHA256 = {
    'train': '026610b38a04930b84468cd6a7407ec9de52393d42eff910d9783856f21adaa6',
    'dev': '524aeba840c7170281902406f394071bb8d4d8ffc4185d80ed7d1bc3ab03de32',
    'test': '9d5591a373a17575f2988f5b5951fa5027fb695c53ce0f857f9497168db51f20',
}
MIND = 'MINDTOPK'
PHASES = ('train', 'dev', 'test')
HEADER = ('user_id', 'item_id', 'time')
CLICK = re.compile(rb'(N\d+)-1(?= |$)')


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def download(url, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        print(f'Downloading {destination.name}', flush=True)
        temporary = destination.with_suffix('.partial')
        with urlopen(url, timeout=90) as response, temporary.open('wb') as stream:
            shutil.copyfileobj(response, stream, length=4 * 1024 * 1024)
        temporary.replace(destination)
    return destination


def download_grocery():
    target = ROOT / 'data' / GROCERY
    target.mkdir(parents=True, exist_ok=True)
    for phase in PHASES:
        path = target / f'{phase}.csv'
        if path.exists():
            original = path.read_bytes()
        else:
            archive = download(
                f'https://codeload.github.com/THUwangcy/ReChorus/zip/{RECHORUS}',
                ROOT / '.scratch' / f'ReChorus-{RECHORUS}.zip',
            )
            with ZipFile(archive) as source:
                original = source.read(f'ReChorus-{RECHORUS}/data/{GROCERY}/{path.name}')
        # Match the Windows checkout used for the frozen runs on every platform.
        normalized = original.replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')
        if hashlib.sha256(normalized).hexdigest() != GROCERY_SHA256[phase]:
            raise ValueError(f'{path} differs from the pinned ReChorus split')
        if not path.exists() or normalized != original:
            temporary = path.with_suffix('.tmp')
            temporary.write_bytes(normalized)
            temporary.replace(path)


def read_mind_clicks(archives):
    # The notebook counts only positive records to establish the 5-core.
    # Keep compact integer arrays for those records while streaming all impressions.
    users, items, sessions = (array('i') for _ in range(3))
    timestamps = array('q')
    user_ids, item_ids = {}, {}
    day_lookup = {}
    day_zero = None
    for archive in archives:
        print(f'Reading impressions from {archive.name}', flush=True)
        with ZipFile(archive) as source, source.open('behaviors.tsv') as stream:
            for line in stream:
                _, user, time_raw, _, candidates = line.rstrip(b'\r\n').split(b'\t', 4)
                day_raw = time_raw.split(b' ', 1)[0]
                if day_raw not in day_lookup:
                    day_lookup[day_raw] = datetime.strptime(
                        day_raw.decode('ascii'), '%m/%d/%Y'
                    ).replace(tzinfo=timezone.utc)
                day = day_lookup[day_raw]
                if day_zero is None or day < day_zero:
                    day_zero = day
                clicks = CLICK.findall(candidates)
                if not clicks:
                    continue
                session = len(timestamps)
                timestamp = datetime.strptime(
                    time_raw.decode('ascii'), '%m/%d/%Y %I:%M:%S %p'
                ).replace(tzinfo=timezone.utc)
                timestamps.append(int(timestamp.timestamp()))
                user_index = user_ids.setdefault(user, len(user_ids))
                for item in clicks:
                    users.append(user_index)
                    items.append(item_ids.setdefault(item, len(item_ids)))
                    sessions.append(session)
        print(f'Positive records read: {len(users):,}', flush=True)
    return (
        np.asarray(users), np.asarray(items), np.asarray(sessions), np.asarray(timestamps),
        list(user_ids), list(item_ids), int(day_zero.timestamp()),
    )


def mind_split(archives):
    users, items, sessions, times, user_keys, item_keys, day_zero = read_mind_clicks(archives)
    while True:
        retain = (np.bincount(users)[users] >= 5) & (np.bincount(items)[items] >= 5)
        if retain.all():
            break
        users, items, sessions = users[retain], items[retain], sessions[retain]
        if not len(users):
            raise ValueError('MIND 5-core is empty')
    if times[sessions].min() // 86400 != day_zero // 86400:
        raise ValueError('Verify the first day of the retained impressions before splitting')
    core_users = int(np.count_nonzero(np.bincount(users)))
    core_items = int(np.count_nonzero(np.bincount(items)))
    event_time = times[sessions]
    train = event_time < day_zero + 6 * 86400
    incoming = np.unique(sessions[~train])
    # Impression row keys are unique even when IDs repeat across the two archives.
    chronological = incoming[np.argsort(times[incoming], kind='stable')]
    dev_sessions = chronological[:len(chronological) // 2]
    test_sessions = chronological[len(chronological) // 2:]
    warm_users, warm_items = np.unique(users[train]), np.unique(items[train])
    warm = np.isin(users, warm_users) & np.isin(items, warm_items)
    dev = warm & np.isin(sessions, dev_sessions)
    test = warm & np.isin(sessions, test_sessions)
    if not (train.any() and dev.any() and test.any()):
        raise ValueError('MIND contains an empty split')

    user_map = np.zeros(len(user_keys), dtype=np.int32)
    item_map = np.zeros(len(item_keys), dtype=np.int32)
    for old, catalog, mapping in ((warm_users, user_keys, user_map), (warm_items, item_keys, item_map)):
        mapping[sorted(old, key=catalog.__getitem__)] = np.arange(1, len(old) + 1)
    users, items = user_map[users], item_map[items]
    result = {}
    for phase, include in zip(PHASES, (train, dev, test)):
        rows = np.column_stack((users[include], items[include], event_time[include]))
        if phase != 'train':
            rows = rows[np.argsort(rows[:, 2], kind='stable')]
        result[phase] = rows
    return result, {
        'five_core_positive_rows': len(users),
        'five_core_users': core_users,
        'five_core_items': core_items,
        'first_day_utc': datetime.fromtimestamp(day_zero, timezone.utc).date().isoformat(),
        'last_train_day_index': 5,
        'pre_filter_dev_impressions': len(dev_sessions),
        'pre_filter_test_impressions': len(test_sessions),
        'warm_dev_impressions': len(np.unique(sessions[dev])),
        'warm_test_impressions': len(np.unique(sessions[test])),
        'dev_test_impression_overlap': 0,
        'sampling': 'all users and all interactions from both labeled archives',
        'negative_seeds': {'dev': 1, 'test': 2},
    }


def write_mind_splits(splits):
    target = ROOT / 'data' / MIND
    target.mkdir(parents=True, exist_ok=True)
    clicked = defaultdict(set)
    for rows in splits.values():
        for user, item, _ in rows:
            clicked[int(user)].add(int(item))
    train_items = splits['train'][:, 1]
    _, first_occurrence = np.unique(train_items, return_index=True)
    catalog = train_items[np.sort(first_occurrence)]
    for phase, rows in splits.items():
        temp = target / f'{phase}.tmp'
        with temp.open('w', newline='', encoding='utf-8') as file:
            writer = csv.writer(file, delimiter='\t', lineterminator='\n')
            if phase == 'train':
                writer.writerow(HEADER)
                writer.writerows(rows)
            else:
                writer.writerow((*HEADER, 'neg_items'))
                rng = np.random.RandomState(1 if phase == 'dev' else 2)
                initial_draws = rng.randint(len(catalog), size=(len(rows), 99))
                for (user, item, time), draws in zip(rows, initial_draws):
                    known = clicked[int(user)]
                    if len(catalog) - len(known) < 99:
                        raise ValueError(f'Fewer than 99 eligible negatives for user {user}')
                    negatives, seen = [], set()
                    for index in draws:
                        candidate = int(catalog[index])
                        while candidate in known or candidate in seen:
                            candidate = int(catalog[rng.randint(len(catalog))])
                        negatives.append(candidate)
                        seen.add(candidate)
                    writer.writerow((user, item, time, negatives))
        temp.replace(target / f'{phase}.csv')


def audit(name):
    directory = ROOT / 'data' / name
    known = defaultdict(set)
    stats, all_items = {}, set()
    for phase in PHASES:
        path = directory / f'{phase}.csv'
        users, items = set(), set()
        low, high, rows = float('inf'), float('-inf'), 0
        with path.open(newline='', encoding='utf-8-sig') as file:
            for row in csv.DictReader(file, delimiter='\t'):
                user, item, time = int(row['user_id']), int(row['item_id']), float(row['time'])
                known[user].add(item)
                users.add(user)
                items.add(item)
                rows += 1
                low, high = min(low, time), max(high, time)
        if not rows:
            raise ValueError(f'{name}/{phase} is empty')
        stats[phase] = dict(rows=rows, users=len(users), items=len(items), time_min=low,
                            time_max=high, sha256=sha256(path))
        all_items.update(items)
        if phase == 'train':
            unique_edges = sum(map(len, known.values()))
            train_users, train_items = users, items
        else:
            stats[phase]['unseen_users'] = len(users - train_users)
            stats[phase]['unseen_items'] = len(items - train_items)

    train_item_counts = defaultdict(int)
    with (directory / 'train.csv').open(newline='', encoding='utf-8-sig') as file:
        for row in csv.DictReader(file, delimiter='\t'):
            train_item_counts[int(row['item_id'])] += 1
    for phase in ('dev', 'test'):
        duplicate_rows, known_rows, cold_rows = 0, 0, 0
        positive_counts, negative_counts = [], []
        with (directory / f'{phase}.csv').open(newline='', encoding='utf-8-sig') as file:
            for row in csv.DictReader(file, delimiter='\t'):
                user, item = int(row['user_id']), int(row['item_id'])
                candidates = literal_eval(row['neg_items'])
                unique = set(candidates)
                if len(candidates) != 99 or not unique <= all_items:
                    raise ValueError(f'Expected 99 in-catalog negatives in {name}/{phase}')
                duplicate_rows += len(unique) != 99
                known_rows += bool(unique & known[user])
                cold_rows += item not in train_items
                positive_counts.append(train_item_counts[item])
                negative_counts.extend(train_item_counts[negative] for negative in candidates)
        if known_rows or (name == MIND and (duplicate_rows or cold_rows or stats[phase]['unseen_users'])):
            raise ValueError(f'Candidate audit failed for {name}/{phase}')
        stats[phase].update(negative_slots=99, duplicate_negative_rows=duplicate_rows,
                            known_positive_as_negative_rows=known_rows, unseen_positive_rows=cold_rows,
                            positive_train_freq_median=float(np.median(positive_counts)),
                            negative_train_freq_median=float(np.median(negative_counts)))
    stats.update(users=len(known), items=len(all_items), unique_train_edges=unique_edges,
                 train_density=unique_edges / (len(known) * len(all_items)))
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset', choices=('grocery', 'mind'))
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    name = GROCERY if args.dataset == 'grocery' else MIND
    manifests = ROOT / 'results' / 'data'
    manifests.mkdir(parents=True, exist_ok=True)
    manifest = manifests / f'{name}.json'
    if args.audit_only:
        provenance = json.loads(manifest.read_text(encoding='utf-8'))['source'] if manifest.exists() else {}
    elif name == GROCERY:
        download_grocery()
        provenance = {'rechorus_commit': RECHORUS}
    else:
        base = f'https://huggingface.co/datasets/Recommenders/MIND/resolve/{MIND_RELEASE}'
        raw = ROOT / 'data' / 'MIND_Large' / 'raw'
        archives = [download(f'{base}/{name}', raw / name) for name in MIND_FILES]
        hashes = {archive.name: sha256(archive) for archive in archives}
        if hashes != MIND_SHA256:
            raise ValueError(f'MIND raw ZIPs do not match the pinned official distribution: {hashes}')
        splits, provenance = mind_split(archives)
        write_mind_splits(splits)
        provenance.update(rechorus_commit=RECHORUS, source_url=base, raw_sha256=hashes)
    result = {'dataset': name, 'source': provenance, **audit(name)}
    if name == GROCERY and any(result[phase]['sha256'] != GROCERY_SHA256[phase] for phase in PHASES):
        raise ValueError('Grocery split files do not match the pinned ReChorus distribution')
    manifest.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
