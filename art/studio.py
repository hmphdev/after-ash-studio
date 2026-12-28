"""After Ash Blender studio dispatcher — executed by GitHub Actions only.

Reads SCULPT_TARGET / SUBJECT and QUALITY from the workflow environment, builds
important hero assets, and writes the artifact contract into out/.
"""
import json
import os
import sys
from pathlib import Path

if os.environ.get('GITHUB_ACTIONS') != 'true':
    raise SystemExit('Run this job on the studio GitHub Actions runner, never run Blender locally.')

sys.path.insert(0, str(Path(__file__).resolve().parent))

import heroine

OUT = Path('out').resolve()
OUT.mkdir(parents=True, exist_ok=True)

subject = (os.environ.get('SCULPT_TARGET') or os.environ.get('SUBJECT') or 'all').strip().lower()
quality = (os.environ.get('QUALITY') or 'final').strip().lower()
if quality not in ('preview', 'final'):
    quality = 'final'

print(f'After Ash studio | subject={subject} quality={quality}', flush=True)

manifests = {}
if subject in ('heroine', 'all'):
    manifests['heroine'] = heroine.build_heroine(OUT, quality=quality)
else:
    raise SystemExit(f'Unknown subject: {subject}')

summary = {
    'studio': 'hmphdev/after-ash-studio',
    'subject': subject,
    'quality': quality,
    'assets': manifests,
}
(OUT / 'manifest.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
print('Studio complete:', sorted(p.name for p in OUT.iterdir()), flush=True)
