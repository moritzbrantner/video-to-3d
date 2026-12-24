"""Use an installed Brush, or cache the pinned Linux release on first use."""
import hashlib
from pathlib import Path
import platform
import shutil
import tarfile
import tempfile
from urllib.request import urlopen

NAME = 'brush-app-x86_64-unknown-linux-gnu'
URL = f'https://github.com/ArthurBrussee/brush/releases/download/v0.3.0/{NAME}.tar.xz'
ARCHIVE_HASH = '4f0f9a8785d1951c62df26aae247c02c5bba32b00f40b06df4e1c9b867399e20'
BINARY_HASH = '13d28ee06a388bc4e987774e890b594d60a75bba26064e82b4ee338a78f158a4'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def version(executable):
    """The pinned release version, or None for any other build."""
    return '0.3.0' if digest(Path(executable)) == BINARY_HASH else None


def resolve(configured, runtime):
    installed = shutil.which(configured or 'brush_app')
    if installed:
        return Path(installed).absolute()
    if configured or (platform.system(), platform.machine()) != ('Linux', 'x86_64'):
        raise ValueError('Install Brush 0.3.0 and set --brush to the executable')
    cache = runtime / 'brush-0.3.0'
    cache.mkdir(parents=True, exist_ok=True)
    binary = cache / 'brush_app'
    if binary.is_file() and digest(binary) == BINARY_HASH:
        return binary
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        archive = Path(tmp) / 'brush.tar.xz'
        with urlopen(URL, timeout=60) as source, archive.open('xb') as dest:
            shutil.copyfileobj(source, dest)
        if digest(archive) != ARCHIVE_HASH:
            raise ValueError('Unexpected Brush release archive')
        with tarfile.open(archive, 'r:xz') as package:
            for name in ['LICENSE', 'brush_app']:
                member = package.getmember(f'{NAME}/{name}')
                if not member.isfile():
                    raise ValueError('Expected regular Brush release files')
                path = Path(tmp) / name
                with package.extractfile(member) as source, path.open('xb') as dest:
                    shutil.copyfileobj(source, dest)
        if digest(path) != BINARY_HASH:
            raise ValueError('Unexpected Brush executable')
        path.chmod(0o755)
        (Path(tmp) / 'LICENSE').replace(cache / 'LICENSE')
        path.replace(binary)
    return binary
