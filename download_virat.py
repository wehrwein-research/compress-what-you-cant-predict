#!/usr/bin/env python3
"""Download the VIRAT Ground Dataset from data.kitware.com.

Downloads either individual video files or pre-packaged zip archives.
Uses the Kitware Girder REST API — no authentication required for public data.

Usage:
  # Download all videos (329 files, ~37 GB)
  python download_virat.py -o virat_data

  # Download just the zip archives (~37 GB, easier to resume)
  python download_virat.py -o virat_data --zips

  # Download only videos matching a pattern
  python download_virat.py -o virat_data --filter "VIRAT_S_000[12]"

  # Download annotations and docs only
  python download_virat.py -o virat_data --annotations

  # List available files without downloading
  python download_virat.py --list

  # Dry run
  python download_virat.py -o virat_data --dry-run
"""

import argparse
import os
import re
import urllib.request
import json

API = 'https://data.kitware.com/api/v1'

# Folder IDs from the VIRAT Ground Dataset collection
FOLDERS = {
    'videos': '56f581ce8d777f753209ca43',
    'annotations': '56f57e748d777f753209bed8',
    'docs': '56f581c78d777f753209c9c2',
    'homographies': '56f581c88d777f753209c9d2',
    'zipfiles': '67914c93f07d3010406a7cf9',
}


def api_get(path):
    url = f'{API}/{path}'
    with urllib.request.urlopen(url) as resp:
        return json.loads(resp.read())


def list_items(folder_id, limit=500):
    """List all items in a Girder folder."""
    items = []
    offset = 0
    while True:
        batch = api_get(f'item?folderId={folder_id}&limit={limit}&offset={offset}')
        if not batch:
            break
        items.extend(batch)
        offset += len(batch)
        if len(batch) < limit:
            break
    return items


def download_file(item_id, name, dest_dir, dry_run=False):
    """Download a single file from Girder."""
    path = os.path.join(dest_dir, name)
    url = f'{API}/item/{item_id}/download'

    if os.path.exists(path):
        # Check size matches
        expected = api_get(f'item/{item_id}')['size']
        actual = os.path.getsize(path)
        if actual == expected:
            print(f'  skip {name} (already complete)')
            return
        print(f'  resume {name} ({actual}/{expected} bytes)')

    if dry_run:
        print(f'  would download {name}')
        return

    os.makedirs(dest_dir, exist_ok=True)
    print(f'  downloading {name}...', end='', flush=True)
    urllib.request.urlretrieve(url, path)
    size_mb = os.path.getsize(path) / 1e6
    print(f' {size_mb:.0f} MB')


def main():
    parser = argparse.ArgumentParser(description='Download VIRAT Ground Dataset')
    parser.add_argument('-o', '--output', default='virat_data', help='Output directory')
    parser.add_argument('--zips', action='store_true', help='Download zip archives instead of individual files')
    parser.add_argument('--annotations', action='store_true', help='Download annotations and docs only')
    parser.add_argument('--videos-only', action='store_true', help='Download videos only (no annotations)')
    parser.add_argument('--filter', type=str, default=None, help='Regex filter on filenames')
    parser.add_argument('--list', action='store_true', help='List files without downloading')
    parser.add_argument('--dry-run', action='store_true', help='Show what would be downloaded')
    args = parser.parse_args()

    if args.list:
        for section, folder_id in FOLDERS.items():
            items = list_items(folder_id)
            total = sum(i['size'] for i in items)
            print(f'\n{section}/ ({len(items)} files, {total / 1e9:.2f} GB)')
            for item in items:
                print(f'  {item["name"]:55s} {item["size"] / 1e6:8.1f} MB')
        return

    if args.zips:
        # Download pre-packaged zip archives
        items = list_items(FOLDERS['zipfiles'])
        total = sum(i['size'] for i in items)
        print(f'Zip archives: {len(items)} files, {total / 1e9:.1f} GB')
        dest = os.path.join(args.output, 'zipfiles')
        for item in items:
            download_file(item['_id'], item['name'], dest, args.dry_run)
        return

    downloads = []

    if not args.videos_only:
        # Annotations
        for item in list_items(FOLDERS['annotations']):
            downloads.append(('annotations', item))
        # Docs
        for item in list_items(FOLDERS['docs']):
            downloads.append(('docs', item))
        # Homographies
        for item in list_items(FOLDERS['homographies']):
            downloads.append(('homographies', item))

    if not args.annotations:
        # Videos
        for item in list_items(FOLDERS['videos']):
            downloads.append(('videos', item))

    # Apply filter
    if args.filter:
        pattern = re.compile(args.filter)
        downloads = [(section, item) for section, item in downloads if pattern.search(item['name'])]

    total = sum(item['size'] for _, item in downloads)
    print(f'{len(downloads)} files, {total / 1e9:.1f} GB total')

    for section, item in downloads:
        dest = os.path.join(args.output, section)
        download_file(item['_id'], item['name'], dest, args.dry_run)

    print('\nDone.')


if __name__ == '__main__':
    main()
