"""Package the native build. Windows keeps its PowerShell CLI and Skill packager."""
import hashlib
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_SHA256 = '1a87a977d58b01aebf01f836da116d22411b481cad5a807467cdc5c5708d4eb2'
PAYLOAD = (
    'chotu_tts', 'model.weights', 'vocab.json',
    'af_bella.bin', 'af_heart.bin', 'af_nicole.bin', 'am_adam.bin',
    'am_fenrir.bin', 'am_michael.bin', 'bf_emma.bin', 'bm_lewis.bin',
    'LICENSE', 'NOTICE', 'licenses/Apache-2.0.txt', 'licenses/ONNXRuntime-MIT.txt',
)


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def package_unix(destination):
    system = {'darwin': 'macos', 'linux': 'linux'}[sys.platform]
    arch = {'x86_64': 'x64', 'aarch64': 'arm64', 'arm64': 'arm64'}[platform.machine().lower()]
    base = f'chotu-tts-{system}-{arch}'
    archive_name = f'{base}.tar.gz'
    destination.mkdir(parents=True, exist_ok=True)
    for entry in destination.iterdir():
        if entry.name not in (archive_name, 'SHA256SUMS.txt') or not entry.is_file():
            raise SystemExit(f'Choose a clean output directory. Found {entry}')

    with tempfile.TemporaryDirectory(dir=destination) as name:
        staging = Path(name)
        runtime = staging / base
        runtime.mkdir()
        for relative in PAYLOAD:
            target = runtime / relative
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(ROOT / relative, target)
        if checksum(runtime / 'model.weights') != WEIGHTS_SHA256:
            raise SystemExit('model.weights does not match NOTICE')
        shutil.copyfile(ROOT / 'docs/QUICKSTART.md', runtime / 'README.md')
        files = sorted((*PAYLOAD, 'README.md'))
        manifest = ''.join(f'{checksum(runtime / path)}  {path}\n' for path in files)
        (runtime / 'SHA256SUMS.txt').write_text(manifest, encoding='ascii')
        archive = staging / archive_name
        with tarfile.open(archive, 'w:gz') as package:
            for path in [*files, 'SHA256SUMS.txt']:
                source = runtime / path
                info = package.gettarinfo(str(source), arcname=f'{base}/{path}')
                info.mode = 0o755 if path == 'chotu_tts' else 0o644
                info.uid = info.gid = 0
                info.uname = info.gname = ''
                with source.open('rb') as data:
                    package.addfile(info, data)
        sums = staging / 'SHA256SUMS.txt'
        sums.write_text(f'{checksum(archive)}  {archive_name}\n', encoding='ascii')
        archive.replace(destination / archive_name)
        sums.replace(destination / sums.name)


if __name__ == '__main__':
    if len(sys.argv) > 2:
        raise SystemExit('usage: python tools/package.py [destination]')
    destination = Path(sys.argv[1] if len(sys.argv) == 2 else 'release').resolve()
    if sys.platform == 'win32':
        subprocess.run(['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File',
                        ROOT / 'tools/package.ps1', '-Destination', destination], check=True)
    else:
        package_unix(destination)
