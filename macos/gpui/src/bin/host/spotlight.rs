use anyhow::{Context, Result, ensure};
use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use block2::{DynBlock, RcBlock};
use objc2::AnyThread;
use objc2_core_spotlight::{CSSearchableIndex, CSSearchableItem, CSSearchableItemAttributeSet};
use objc2_foundation::{NSArray, NSError, NSString, NSURL};
use objc2_uniform_type_identifiers::UTTypeText;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
    sync::mpsc,
};
use url::Url;

use super::runtime::private_json;

pub struct Spotlight {
    root: PathBuf,
    records: BTreeMap<String, BTreeSet<String>>,
    routes: Routes,
    generations: BTreeMap<String, Generation>,
}

/// One batch of a source inventory. A request without a generation is a
/// complete inventory in one batch.
pub struct Batch<'a> {
    pub generation: &'a str,
    pub index: u64,
    pub last: bool,
    /// The service opens version 2 record links.
    pub exact_links: bool,
}

/// Batches received so far. Nothing is donated before the last batch, so an
/// interrupted update leaves the previous inventory unchanged.
struct Generation {
    id: String,
    next: u64,
    records: Vec<Value>,
}

/// Version of the record links. Links without a version carry only a title
/// search; version 2 links name the record by its base64url external ID for
/// a direct lookup.
const LINK_VERSION: &str = "2";

fn record_link(source: &str, id: &str, title: &str, exact: bool) -> Url {
    let mut route = Url::parse("ragrep://record").unwrap();
    route.path_segments_mut().unwrap().push(source);
    if exact {
        route
            .query_pairs_mut()
            .append_pair("v", LINK_VERSION)
            .append_pair("id", &URL_SAFE_NO_PAD.encode(id));
    } else {
        route.query_pairs_mut().append_pair("id", id);
    }
    route.query_pairs_mut().append_pair("query", title);
    route
}

#[derive(Default, Deserialize, Serialize)]
struct Routes {
    links: BTreeMap<String, String>,
}

impl Spotlight {
    pub fn new(root: &Path) -> Self {
        Self {
            root: root.to_owned(),
            records: read_json(&root.join("spotlight-ledger.json")),
            routes: read_json(&root.join("spotlight-links.json")),
            generations: BTreeMap::new(),
        }
    }

    pub fn replace(&mut self, source: &str, records: &[Value], batch: Batch) -> Result<()> {
        ensure!(
            !source.is_empty(),
            "A source is required for Spotlight publication."
        );
        if batch.index == 0 {
            self.generations.insert(
                source.into(),
                Generation {
                    id: batch.generation.into(),
                    next: 0,
                    records: Vec::new(),
                },
            );
        }
        let generation = self
            .generations
            .get_mut(source)
            .filter(|g| g.id == batch.generation && g.next == batch.index)
            .context("The Spotlight inventory batch is out of order; restart its publication.")?;
        generation.records.extend_from_slice(records);
        generation.next += 1;
        if !batch.last {
            return Ok(());
        }
        let records = self
            .generations
            .remove(source)
            .map(|generation| generation.records)
            .unwrap_or_default();
        self.publish(source, &records, batch.exact_links)
    }

    fn publish(&mut self, source: &str, records: &[Value], exact_links: bool) -> Result<()> {
        let domain = NSString::from_str(&domain(source));
        let mut routes = BTreeMap::new();
        let mut items = Vec::with_capacity(records.len());
        for record in records {
            let id = record["id"]
                .as_str()
                .filter(|id| !id.is_empty())
                .context("A published record is missing its identity.")?;
            let identifier = format!("ragrep:{}", hash(&format!("{source}\0{id}")));
            let title = record["title"].as_str().unwrap_or_default();
            let text = record["searchableText"].as_str().unwrap_or_default();
            let route = record_link(source, id, title, exact_links);
            let url = NSURL::URLWithString(&NSString::from_str(route.as_str()))
                .context("Could not create a Spotlight record URL.")?;
            let attrs = unsafe {
                CSSearchableItemAttributeSet::initWithContentType(
                    CSSearchableItemAttributeSet::alloc(),
                    UTTypeText,
                )
            };
            let item_id = NSString::from_str(&identifier);
            let description: String = text.chars().take(32_000).collect();
            // These attribute setters accept the declared Foundation types.
            let item = unsafe {
                attrs.setTitle(Some(&NSString::from_str(title)));
                attrs.setContentDescription(Some(&NSString::from_str(&description)));
                attrs.setTextContent(Some(&NSString::from_str(text)));
                attrs.setContentURL(Some(&url));
                attrs.setRelatedUniqueIdentifier(Some(&item_id));
                CSSearchableItem::initWithUniqueIdentifier_domainIdentifier_attributeSet(
                    CSSearchableItem::alloc(),
                    Some(&item_id),
                    Some(&domain),
                    &attrs,
                )
            };
            routes.insert(identifier, route.into());
            items.push(item);
        }
        let desired: BTreeSet<_> = routes.keys().cloned().collect();

        // Retain the union of the old and new identifiers until the OS acknowledges
        // donation and deletion. A retry can therefore clean up a partial update.
        self.routes.links.extend(routes);
        self.records
            .entry(source.into())
            .or_default()
            .extend(desired.iter().cloned());
        self.persist()?;
        let index = index();
        if !items.is_empty() {
            let items = NSArray::from_retained_slice(&items);
            completed(|handler| unsafe {
                index.indexSearchableItems_completionHandler(&items, Some(handler));
            })?;
        }
        let removed: Vec<_> = self.records[source].difference(&desired).cloned().collect();
        if !removed.is_empty() {
            let stale = NSArray::from_retained_slice(
                &removed
                    .iter()
                    .map(|id| NSString::from_str(id))
                    .collect::<Vec<_>>(),
            );
            completed(|handler| unsafe {
                index.deleteSearchableItemsWithIdentifiers_completionHandler(&stale, Some(handler));
            })?;
        }

        for identifier in removed {
            self.routes.links.remove(&identifier);
        }
        self.records.insert(source.into(), desired);
        self.persist()
    }

    pub fn remove(&mut self, source: &str) -> Result<()> {
        ensure!(
            !source.is_empty(),
            "A source is required for Spotlight removal."
        );
        let domain = NSString::from_str(&domain(source));
        let index = index();
        let domains = NSArray::from_slice(&[&*domain]);
        completed(|handler| unsafe {
            index.deleteSearchableItemsWithDomainIdentifiers_completionHandler(
                &domains,
                Some(handler),
            );
        })?;
        self.records.remove(source);
        self.generations.remove(source);
        self.routes.links.retain(|_, link| {
            !Url::parse(link).is_ok_and(|url| url.path().strip_prefix('/') == Some(source))
        });
        self.persist()
    }

    fn persist(&self) -> Result<()> {
        private_json(&self.root.join("spotlight-links.json"), &self.routes)?;
        private_json(&self.root.join("spotlight-ledger.json"), &self.records)
    }
}

pub fn resolve(root: &Path, identifier: &str) -> Option<String> {
    let routes: Routes = read_json(&root.join("spotlight-links.json"));
    let link = routes.links.get(identifier)?;
    let url = Url::parse(link).ok()?;
    (url.scheme() == "ragrep" && url.host_str() == Some("record")).then(|| link.clone())
}

fn read_json<T: for<'de> Deserialize<'de> + Default>(path: &Path) -> T {
    fs::File::open(path)
        .ok()
        .and_then(|file| serde_json::from_reader(file).ok())
        .unwrap_or_default()
}

fn index() -> objc2::rc::Retained<CSSearchableIndex> {
    let name = NSString::from_str("dev.ragrep.knowledge");
    unsafe { CSSearchableIndex::initWithName(CSSearchableIndex::alloc(), &name) }
}

fn completed(operation: impl FnOnce(&DynBlock<dyn Fn(*mut NSError)>)) -> Result<()> {
    let (send, receive) = mpsc::sync_channel(1);
    let handler = RcBlock::new(move |error: *mut NSError| {
        // Core Spotlight passes either a valid NSError for the duration of
        // this callback or nil on success.
        let error = unsafe { error.as_ref() }.map(|error| error.localizedDescription().to_string());
        let _ = send.try_send(error);
    });
    operation(&handler);
    if let Some(error) = receive
        .recv()
        .context("Spotlight operation did not complete")?
    {
        anyhow::bail!("{error}");
    }
    Ok(())
}

fn domain(source: &str) -> String {
    format!("dev.ragrep.source.{}", hash(source))
}

fn hash(value: &str) -> String {
    format!("{:x}", Sha256::digest(value.as_bytes()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn batches_publish_nothing_before_the_last_and_reject_another_order() {
        let root = std::env::temp_dir().join(format!("ragrep-spotlight-{}", std::process::id()));
        let mut spotlight = Spotlight::new(&root);
        let batch = |generation, index| Batch {
            generation,
            index,
            last: false,
            exact_links: true,
        };
        let records = [json!({"id":"a","title":"A","searchableText":"text"})];
        spotlight.replace("notes", &records, batch("g", 0)).unwrap();
        assert!(spotlight.records.is_empty());
        assert!(spotlight.routes.links.is_empty());
        assert!(!root.join("spotlight-ledger.json").exists());
        assert!(spotlight.replace("notes", &records, batch("g", 2)).is_err());
        assert!(
            spotlight
                .replace("notes", &records, batch("other", 1))
                .is_err()
        );
        spotlight.replace("notes", &records, batch("h", 0)).unwrap();
        spotlight.replace("notes", &records, batch("h", 1)).unwrap();
        assert_eq!(spotlight.generations["notes"].records.len(), 2);
    }

    #[test]
    fn record_links_are_exact_only_for_a_service_that_opens_them() {
        for (external_id, encoded_id) in [("..", "Li4"), ("Li4", "TGk0")] {
            assert_eq!(
                record_link("notes", external_id, "", true).as_str(),
                format!("ragrep://record/notes?v=2&id={encoded_id}&query=")
            );
        }
        assert_eq!(
            record_link("notes", "a b", "T", false).as_str(),
            "ragrep://record/notes?id=a+b&query=T"
        );
    }
}
