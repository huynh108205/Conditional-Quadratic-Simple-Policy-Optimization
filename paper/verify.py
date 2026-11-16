#!/usr/bin/env python3
"""Read-only, standard-library verification of this prepared artifact bundle."""
import ast
import csv
import hashlib
import itertools
import json
from pathlib import Path
import re
import sys
from urllib.parse import unquote


ROOT = Path(__file__).resolve().parents[1]
LOCAL_ONLY = {'.git', '__pycache__', '.venv', 'venv', '.pytest_cache',
              '.mypy_cache', '.ruff_cache', 'runs', 'outputs', 'checkpoints',
              'videos', 'wandb'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(name):
    with (ROOT / 'paper' / 'data' / name).open(newline='') as stream:
        return list(csv.DictReader(stream))


def verify():
    manifest_name = 'paper/provenance/bundle-sha256.json'
    manifest = json.loads((ROOT / manifest_name).read_text())
    actual = {str(p.relative_to(ROOT)) for p in ROOT.rglob('*') if p.is_file()
              and not (set(p.relative_to(ROOT).parts) & LOCAL_ONLY)}
    require(actual == set(manifest['files']) | {manifest_name},
            'File inventory differs from the preparation manifest')
    for name, expected in manifest['files'].items():
        path = ROOT / name
        require(not path.is_symlink() and path.resolve().is_relative_to(ROOT),
                f'Unexpected external path: {name}')
        require(digest(path) == expected, f'Changed file: {name}')
    copied = json.loads((ROOT / 'paper/provenance/copied-files.json').read_text())
    for name, record in copied['files'].items():
        require(digest(ROOT / name) == record['sha256'], f'Changed copy: {name}')

    local = {p.stem for p in (ROOT / 'mujoco').glob('*.py')}
    dependencies = {'gymnasium', 'numpy', 'torch', 'tqdm'}
    python_files = [ROOT / name for name in sorted(actual) if name.endswith('.py')]
    for path in python_files:
        tree = ast.parse(path.read_text(), filename=str(path))
        compile(tree, str(path), 'exec')
        if path.parent.name == 'mujoco':
            for node in ast.walk(tree):
                names = []
                if isinstance(node, ast.Import):
                    names = [item.name.split('.')[0] for item in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    names = [node.module.split('.')[0]]
                for name in names:
                    require(name in local | dependencies | sys.stdlib_module_names,
                            f'Undocumented or missing import in {path.name}: {name}')

    paper = ROOT / 'paper'
    latex = (paper / 'paper.tex').read_text()
    assets = re.findall(r'\\(?:input|includegraphics)(?:\[[^\]]*\])?\{([^}]+)\}', latex)
    for name in assets:
        require((paper / name).is_file(), f'Missing paper asset: {name}')
    for path in (ROOT / name for name in sorted(actual) if name.endswith('.md')):
        document = path.read_text()
        targets = re.findall(r'\]\(([^\s)]+)\)', document)
        targets += re.findall(r'<img\b[^>]*\bsrc=["\']([^"\']+)["\']', document)
        for target in targets:
            if '://' in target or target.startswith(('#', 'mailto:')):
                continue
            target = unquote(target.split('#', 1)[0])
            require((path.parent / target).exists(),
                    f'Broken local link in {path.relative_to(ROOT)}: {target}')

    config = json.loads((ROOT / 'mujoco/paper_3layer.json').read_text())
    cells = read_csv('cells126-input.csv')
    main = read_csv('endpoints-per-seed.csv')
    key = lambda row: (row['task'], row['arm'], int(row['seed']))
    index = {key(row): row for row in cells}
    expected_main = set(itertools.product(config['environments'],
        ['F', 'BC', 'N2_BC'], config['seeds']['reporting']))
    expected_extra = set(itertools.product(config['environments'],
        ['F_N2'], config['seeds']['factorial']))
    require(len(cells) == len(index) == 126 and set(index) == expected_main | expected_extra,
            '126-cell cohort is incomplete or duplicated')
    require(len(main) == 108 and {key(row) for row in main} == expected_main,
            '108-cell main cohort is incomplete or duplicated')
    for row in main:
        require(row['endpoint'] == index[key(row)]['endpoint'],
                f'Inconsistent main endpoint: {key(row)}')
    require(config['policy_layers'] == 3 and config['unique_cells'] == 126,
            'Unexpected study scope')
    print(json.dumps({
        'verdict': 'PASS', 'files': len(actual), 'copied_files': len(copied['files']),
        'python_syntax_checked': len(python_files), 'paper_assets': len(assets),
        'main_cells': len(main), 'unique_cells': len(cells),
        'scope': 'Static packaging checks only; no training or runtime reproduction'
    }, indent=2))


if __name__ == '__main__':
    try:
        verify()
    except (OSError, ValueError, KeyError) as error:
        print(f'FAIL: {error}', file=sys.stderr)
        sys.exit(1)
