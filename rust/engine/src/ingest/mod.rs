pub mod chunk;
pub mod pipeline;
pub mod plugin;
pub mod records;

use anyhow::{bail, Result};
use sha2::{Digest, Sha256};

use crate::ingest::plugin::Target;
use crate::models::{Asset, Document};

/// The documents of each index, owned by the caller and read at publish time.
pub trait Source {
    /// Pass every document of `target` to `emit`, in any order. When a
    /// document id repeats, the last one wins.
    fn documents(
        &self,
        target: &Target,
        emit: &mut dyn FnMut(Document) -> Result<()>,
    ) -> Result<()>;

    /// The bytes of image `asset` of the document whose id is `document`, or
    /// `None` when the source does not serve them; the publish then leaves
    /// that image segment out. Asset ids are unique only within a document,
    /// and the answer holds for that document alone, even when another
    /// document declares the same hash. A publish asks for the bytes of each
    /// image segment whose vector its embed cache misses, and never without
    /// an embedder.
    fn asset(&self, document: &str, asset: &Asset) -> Result<Option<Vec<u8>>> {
        let _ = (document, asset);
        Ok(None)
    }

    /// Whether image `asset` of the document whose id is `document` may be
    /// in the index. A publish asks this, in place of [`Self::asset`], for
    /// each image segment whose vector it already holds; `false` leaves the
    /// segment out as `None` from `asset` does. The default reads the bytes
    /// through `asset` and checks them like a publish that reads them, so
    /// bytes that do not match `asset.hash` fail the publish. A source with a
    /// cheaper check overrides it and answers for those bytes.
    fn permits(&self, document: &str, asset: &Asset) -> Result<bool> {
        let Some(bytes) = self.asset(document, asset)? else {
            return Ok(false);
        };
        verify_asset(document, asset, &bytes)?;
        Ok(true)
    }
}

/// Fail unless `bytes` have the sha256 that `asset` of `document` declares.
pub fn verify_asset(document: &str, asset: &Asset, bytes: &[u8]) -> Result<()> {
    let actual = format!("{:x}", Sha256::digest(bytes));
    if actual != asset.hash {
        bail!(
            "asset {} of document {document} has sha256 {actual}, not the declared {}",
            asset.id,
            asset.hash
        );
    }
    Ok(())
}
