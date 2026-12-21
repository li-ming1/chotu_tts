"""Verify the native Actions artifacts before assembling a single release directory."""
import hashlib
from pathlib import Path
import sys
import tempfile

PACKAGES = {
    'win-x64': ('chotu-tts-win-x64.zip', 'chotu-tts-skill-win-x64.zip'),
    'macos-arm64': ('chotu-tts-macos-arm64.tar.gz',),
    'macos-x64': ('chotu-tts-macos-x64.tar.gz',),
    'linux-x64': ('chotu-tts-linux-x64.tar.gz',),
    'linux-arm64': ('chotu-tts-linux-arm64.tar.gz',),
}


def collect(builds, destination, commit):
    with tempfile.TemporaryDirectory(dir=destination.parent) as name:
        staging = Path(name) / 'release'
        staging.mkdir()
        manifest = []
        for target, filenames in PACKAGES.items():
            job = builds / f'native-{target}'
            if (job / 'commit.txt').read_text(encoding='ascii').strip() != commit:
                raise SystemExit(f'{target}: wrong commit')
            packages = job / 'packages'
            if {p.name for p in packages.iterdir()} != {*filenames, 'SHA256SUMS.txt'}:
                raise SystemExit(f'{target}: missing or unexpected files')
            lines = []
            for filename in filenames:
                data = (packages / filename).read_bytes()
                if not data:
                    raise SystemExit(f'{filename} is empty')
                lines.append(f'{hashlib.sha256(data).hexdigest()}  {filename}')
                (staging / filename).write_bytes(data)
            expected = (packages / 'SHA256SUMS.txt').read_text(encoding='ascii').splitlines()
            if sorted(lines) != sorted(expected):
                raise SystemExit(f'{target}: checksum mismatch')
            manifest.extend(lines)
        (staging / 'SHA256SUMS.txt').write_text('\n'.join(manifest) + '\n', encoding='ascii', newline='\n')
        staging.rename(destination)


if __name__ == '__main__':
    source, output, sha = sys.argv[1:]
    collect(Path(source), Path(output), sha)
