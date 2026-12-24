use std::fs::File;
use std::ops::Deref;
use std::path::Path;

use memmap2::Mmap;

/// Immutable byte backing shared by owned byte-array loaders and read-only file mappings.
pub enum BackingBytes {
    Owned(Vec<u8>),
    Mmap(Mmap),
}

impl BackingBytes {
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let file =
            File::open(path).map_err(|err| format!("Failed to open {}: {err}", path.display()))?;
        let meta = file
            .metadata()
            .map_err(|err| format!("Failed to stat {}: {err}", path.display()))?;
        if !meta.is_file() || meta.len() == 0 {
            return Err(format!("Expected non-empty regular file: {}", path.display()));
        }
        // SAFETY: Read-only mapping of an immutable model pack file validated before use.
        let mmap = unsafe {
            Mmap::map(&file).map_err(|err| format!("Failed to mmap {}: {err}", path.display()))?
        };
        Ok(Self::Mmap(mmap))
    }
}

impl Deref for BackingBytes {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        match self {
            Self::Owned(vec) => vec.as_slice(),
            Self::Mmap(mmap) => mmap.as_ref(),
        }
    }
}

impl AsRef<[u8]> for BackingBytes {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self
    }
}
