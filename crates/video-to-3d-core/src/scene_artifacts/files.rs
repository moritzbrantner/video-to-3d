//! Files inside a project: placed atomically and read against their recorded hash.

use crate::scene_project::{ContentHash, ProjectPath};
use std::fs;
use std::path::{Path, PathBuf};

/// Directory part of a project path (`None` for a top-level file).
pub(super) fn parent(path: &ProjectPath) -> Option<&str> {
    path.as_str().rsplit_once('/').map(|(parent, _)| parent)
}

pub(super) fn sibling(path: &ProjectPath, relative: &str) -> Result<ProjectPath, String> {
    let joined = match parent(path) {
        Some(parent) => format!("{parent}/{relative}"),
        None => relative.to_owned(),
    };
    ProjectPath::new(joined).map_err(|error| error.to_string())
}

/// Write through a temporary sibling and rename, so readers never observe a
/// partially written file.
pub(super) fn write_atomically(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|error| format!("cannot create {}: {error}", parent.display()))?;
    }
    let mut temporary = path.as_os_str().to_owned();
    temporary.push(".partial");
    let temporary = PathBuf::from(temporary);
    fs::write(&temporary, bytes)
        .map_err(|error| format!("cannot write {}: {error}", temporary.display()))?;
    fs::rename(&temporary, path).map_err(|error| {
        let _ = fs::remove_file(&temporary);
        format!("cannot write {}: {error}", path.display())
    })
}

/// Read a sidecar file and check it against its recorded hash.
pub(crate) fn read_verified(
    root: &Path,
    path: &ProjectPath,
    hash: &ContentHash,
) -> Result<Vec<u8>, String> {
    let bytes = fs::read(path.resolve(root))
        .map_err(|error| format!("cannot read `{}`: {error}", path.as_str()))?;
    if ContentHash::of_bytes(&bytes) != *hash {
        return Err(format!(
            "`{}` does not match its recorded content hash {}",
            path.as_str(),
            hash.as_str()
        ));
    }
    Ok(bytes)
}

/// Bytes read and hashed between cancellation polls.
pub(super) const VERIFIED_READ_CHUNK: usize = 1 << 20;

/// Read a whole file in bounded chunks, polling cancellation before each.
pub(super) fn read_with_cancel(
    root: &Path,
    path: &ProjectPath,
    mut is_canceled: impl FnMut() -> bool,
) -> Result<Vec<u8>, String> {
    use std::io::Read;
    let cannot_read = |error: std::io::Error| format!("cannot read `{}`: {error}", path.as_str());
    let mut file = fs::File::open(path.resolve(root)).map_err(cannot_read)?;
    let length = file.metadata().map_err(cannot_read)?.len() as usize;
    let mut bytes = Vec::with_capacity(length);
    let mut chunk = vec![0_u8; VERIFIED_READ_CHUNK];
    loop {
        if is_canceled() {
            return Err("texture bake was canceled".into());
        }
        let read = file.read(&mut chunk).map_err(cannot_read)?;
        if read == 0 {
            return Ok(bytes);
        }
        bytes.extend_from_slice(&chunk[..read]);
    }
}

/// [`read_verified`] streamed in bounded chunks with cooperative
/// cancellation, rejecting a file of the wrong length before reading it.
pub(crate) fn read_verified_with_cancel(
    root: &Path,
    path: &ProjectPath,
    hash: &ContentHash,
    expected_length: Option<usize>,
    mut is_canceled: impl FnMut() -> bool,
) -> Result<Vec<u8>, String> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let cannot_read = |error: std::io::Error| format!("cannot read `{}`: {error}", path.as_str());
    let mut file = fs::File::open(path.resolve(root)).map_err(cannot_read)?;
    let length = file.metadata().map_err(cannot_read)?.len() as usize;
    if expected_length.is_some_and(|expected| expected != length) {
        return Err(format!(
            "`{}` has {length} bytes; its format requires {}",
            path.as_str(),
            expected_length.unwrap_or_default()
        ));
    }
    let mut bytes = Vec::with_capacity(length);
    let mut hasher = Sha256::new();
    let mut chunk = vec![0_u8; VERIFIED_READ_CHUNK];
    loop {
        if is_canceled() {
            return Err("texture bake was canceled".into());
        }
        let read = file.read(&mut chunk).map_err(cannot_read)?;
        if read == 0 {
            break;
        }
        hasher.update(&chunk[..read]);
        bytes.extend_from_slice(&chunk[..read]);
    }
    let digest: String = hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    if hash.as_str() != format!("sha256:{digest}") {
        return Err(format!(
            "`{}` does not match its recorded content hash {}",
            path.as_str(),
            hash.as_str()
        ));
    }
    Ok(bytes)
}

/// Files a bake created; removed on drop unless the list was cleared after
/// the referencing document was committed.
pub(super) struct CreatedFiles(pub(super) Vec<PathBuf>);

impl Drop for CreatedFiles {
    fn drop(&mut self) {
        for file in &self.0 {
            let _ = fs::remove_file(file);
        }
    }
}
