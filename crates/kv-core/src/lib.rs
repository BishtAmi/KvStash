use bytes::Bytes;
use kv_types::ChunkKey;
use lru::LruCache;
use std::collections::{HashMap, HashSet};
use std::sync::{Mutex, MutexGuard};
use thiserror::Error;

#[derive(Debug, Error, Eq, PartialEq)]
pub enum BackendError {
    #[error("cache lock was poisoned")]
    Poisoned,
    #[error("invalid or conflicting prefix parent")]
    InvalidParent,
    #[error("item size {item_bytes} exceeds cache capacity {capacity_bytes}")]
    ItemTooLarge {
        item_bytes: u64,
        capacity_bytes: u64,
    },
    #[error("item size cannot be represented as u64")]
    ItemSizeOverflow,
    #[error("cache byte accounting invariant was violated")]
    AccountingInvariant,
}

pub trait StorageBackend: Send + Sync {
    fn contains(&self, key: &ChunkKey) -> Result<bool, BackendError>;
    fn put(&self, key: ChunkKey, value: Bytes) -> Result<(), BackendError>;
    /// Returns false if the parent is absent or eviction removes the new leaf.
    fn put_child(
        &self,
        parent: ChunkKey,
        key: ChunkKey,
        value: Bytes,
    ) -> Result<bool, BackendError>;
    fn get(&self, key: &ChunkKey) -> Result<Option<Bytes>, BackendError>;
    fn delete(&self, key: &ChunkKey) -> Result<bool, BackendError>;
    fn used_bytes(&self) -> Result<u64, BackendError>;
}

struct Entry {
    value: Bytes,
    parent: Option<ChunkKey>,
}

struct Inner {
    entries: LruCache<ChunkKey, Entry>,
    children: HashMap<ChunkKey, HashSet<ChunkKey>>,
    used_bytes: u64,
}

impl Inner {
    fn remove(&mut self, key: &ChunkKey) -> bool {
        let Some(entry) = self.entries.pop(key) else {
            return false;
        };
        self.used_bytes -= entry.value.len() as u64;
        if let Some(parent) = entry.parent {
            let siblings = self.children.get_mut(&parent).expect("indexed child");
            siblings.remove(key);
            if siblings.is_empty() {
                self.children.remove(&parent);
            }
        }
        // Explicit DELETE can leave children cached. Keep their links for a refill.
        true
    }

    fn eviction_key(&self) -> Option<ChunkKey> {
        let (&oldest, _) = self.entries.peek_lru()?;
        if !self.children.contains_key(&oldest) {
            return Some(oldest);
        }

        // Restrict the LRU tie-break to leaves below the original candidate.
        let mut pending = vec![oldest];
        let mut leaves = HashSet::new();
        while let Some(key) = pending.pop() {
            if let Some(children) = self.children.get(&key) {
                pending.extend(children.iter().copied());
            } else {
                leaves.insert(key);
            }
        }
        if leaves.len() == 1 {
            return leaves.into_iter().next();
        }
        self.entries
            .iter()
            .rev()
            .map(|(&key, _)| key)
            .find(|key| leaves.contains(key))
    }
}

pub struct MemoryBackend {
    inner: Mutex<Inner>,
    capacity_bytes: u64,
}

impl MemoryBackend {
    pub fn new(capacity_bytes: u64) -> Self {
        Self {
            inner: Mutex::new(Inner {
                entries: LruCache::unbounded(),
                children: HashMap::new(),
                used_bytes: 0,
            }),
            capacity_bytes,
        }
    }

    fn lock(&self) -> Result<MutexGuard<'_, Inner>, BackendError> {
        self.inner.lock().map_err(|_| BackendError::Poisoned)
    }

    fn insert(
        &self,
        parent: Option<ChunkKey>,
        key: ChunkKey,
        value: Bytes,
    ) -> Result<bool, BackendError> {
        let item_bytes = u64::try_from(value.len()).map_err(|_| BackendError::ItemSizeOverflow)?;
        if item_bytes > self.capacity_bytes {
            return Err(BackendError::ItemTooLarge {
                item_bytes,
                capacity_bytes: self.capacity_bytes,
            });
        }

        let mut inner = self.lock()?;
        // A plain PUT replaces the payload without forgetting a known parent.
        let previous = inner.entries.peek(&key).and_then(|entry| entry.parent);
        if let Some(parent) = parent {
            if parent == key || previous.is_some_and(|old| old != parent) {
                return Err(BackendError::InvalidParent);
            }
            if !inner.entries.contains(&parent) {
                return Ok(false);
            }
            // A new leaf cannot form a cycle. Check only when linking a subtree.
            if previous.is_none() && inner.children.contains_key(&key) {
                let mut cursor = Some(parent);
                while let Some(ancestor) = cursor {
                    if ancestor == key {
                        return Err(BackendError::InvalidParent);
                    }
                    cursor = inner.entries.peek(&ancestor).and_then(|entry| entry.parent);
                }
            }
        }
        let parent = parent.or(previous);
        inner.remove(&key);
        if let Some(parent) = parent {
            inner.children.entry(parent).or_default().insert(key);
        }
        // Include the incoming leaf so extending a full chain retains its prefix.
        inner.entries.put(key, Entry { value, parent });
        inner.used_bytes += item_bytes;
        while inner.used_bytes > self.capacity_bytes {
            let victim = inner
                .eviction_key()
                .ok_or(BackendError::AccountingInvariant)?;
            inner.remove(&victim);
        }
        Ok(inner.entries.contains(&key))
    }

    pub fn capacity_bytes(&self) -> u64 {
        self.capacity_bytes
    }
}

impl StorageBackend for MemoryBackend {
    fn contains(&self, key: &ChunkKey) -> Result<bool, BackendError> {
        Ok(self.lock()?.entries.contains(key))
    }

    fn put(&self, key: ChunkKey, value: Bytes) -> Result<(), BackendError> {
        self.insert(None, key, value).map(|_| ())
    }

    fn put_child(
        &self,
        parent: ChunkKey,
        key: ChunkKey,
        value: Bytes,
    ) -> Result<bool, BackendError> {
        self.insert(Some(parent), key, value)
    }

    fn get(&self, key: &ChunkKey) -> Result<Option<Bytes>, BackendError> {
        Ok(self
            .lock()?
            .entries
            .get(key)
            .map(|entry| entry.value.clone()))
    }

    fn delete(&self, key: &ChunkKey) -> Result<bool, BackendError> {
        Ok(self.lock()?.remove(key))
    }

    fn used_bytes(&self) -> Result<u64, BackendError> {
        Ok(self.lock()?.used_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::{BackendError, MemoryBackend, StorageBackend};
    use bytes::Bytes;
    use kv_types::ChunkKey;

    fn key(byte: u8) -> ChunkKey {
        ChunkKey::from_bytes([byte; ChunkKey::LENGTH])
    }

    #[test]
    fn oldest_internal_node_loses_its_leaf_before_an_unrelated_entry() {
        let store = MemoryBackend::new(4);
        let data = Bytes::from_static(b"x");
        store.put(key(1), data.clone()).unwrap();
        store.put_child(key(1), key(2), data.clone()).unwrap();
        store.put(key(4), data.clone()).unwrap();
        store.put_child(key(2), key(3), data.clone()).unwrap();
        store.get(&key(1)).unwrap();
        // LRU order is B, D, C, A. B's leaf C must go before D.
        store.put(key(5), data).unwrap();
        assert!(!store.contains(&key(3)).unwrap());
        for id in [1, 2, 4, 5] {
            assert!(store.contains(&key(id)).unwrap());
        }
    }

    #[test]
    fn branching_prefix_evicts_the_least_recently_read_leaf() {
        let store = MemoryBackend::new(4);
        let data = Bytes::from_static(b"x");
        store.put(key(1), data.clone()).unwrap();
        for (parent, child) in [(1, 2), (2, 3), (1, 4)] {
            store
                .put_child(key(parent), key(child), data.clone())
                .unwrap();
        }
        store.get(&key(3)).unwrap();
        store.put(key(5), data).unwrap();
        assert!(!store.contains(&key(4)).unwrap());
        for id in [1, 2, 3, 5] {
            assert!(store.contains(&key(id)).unwrap());
        }
    }

    #[test]
    fn multiple_evictions_prune_a_chain_from_the_tip() {
        let store = MemoryBackend::new(3);
        let data = Bytes::from_static(b"x");
        store.put(key(1), data.clone()).unwrap();
        store.put_child(key(1), key(2), data.clone()).unwrap();
        store.put_child(key(2), key(3), data).unwrap();
        store.put(key(4), Bytes::from_static(b"xx")).unwrap();
        assert!(store.contains(&key(1)).unwrap());
        assert!(!store.contains(&key(2)).unwrap());
        assert!(!store.contains(&key(3)).unwrap());
        assert_eq!(store.used_bytes().unwrap(), 3);
    }

    #[test]
    fn refill_restores_links_and_rejects_cycles() {
        let store = MemoryBackend::new(3);
        let data = Bytes::from_static(b"x");
        assert!(!store.put_child(key(1), key(2), data.clone()).unwrap());
        store.put(key(1), data.clone()).unwrap();
        store.put_child(key(1), key(2), data.clone()).unwrap();
        store.put_child(key(2), key(3), data.clone()).unwrap();
        store.delete(&key(2)).unwrap();
        assert_eq!(
            store.put_child(key(3), key(2), data.clone()),
            Err(BackendError::InvalidParent)
        );
        assert!(store.put_child(key(1), key(2), data.clone()).unwrap());
        store.put(key(4), data).unwrap();
        assert!(store.contains(&key(2)).unwrap());
        assert!(!store.contains(&key(3)).unwrap());
    }

    #[test]
    fn evicts_least_recently_used_entry_to_meet_budget() {
        let backend = MemoryBackend::new(100);
        backend.put(key(1), Bytes::from(vec![1; 60])).unwrap();
        backend.put(key(2), Bytes::from(vec![2; 40])).unwrap();
        backend.get(&key(1)).unwrap();
        backend.put(key(3), Bytes::from(vec![3; 40])).unwrap();

        assert!(backend.contains(&key(1)).unwrap());
        assert!(!backend.contains(&key(2)).unwrap());
        assert!(backend.contains(&key(3)).unwrap());
        assert_eq!(backend.used_bytes().unwrap(), 100);
    }

    #[test]
    fn replacing_an_entry_updates_accounting() {
        let backend = MemoryBackend::new(10);
        backend.put(key(1), Bytes::from_static(b"123456")).unwrap();
        backend.put(key(1), Bytes::from_static(b"abc")).unwrap();
        assert_eq!(backend.used_bytes().unwrap(), 3);
        assert_eq!(backend.get(&key(1)).unwrap().unwrap().as_ref(), b"abc");
    }

    #[test]
    fn rejects_entries_larger_than_the_entire_budget() {
        let backend = MemoryBackend::new(2);
        assert_eq!(
            backend.put(key(1), Bytes::from_static(b"abc")),
            Err(BackendError::ItemTooLarge {
                item_bytes: 3,
                capacity_bytes: 2
            })
        );
        assert_eq!(backend.used_bytes().unwrap(), 0);
    }

    #[test]
    fn zero_capacity_accepts_only_empty_values() {
        let backend = MemoryBackend::new(0);
        backend.put(key(1), Bytes::new()).unwrap();
        assert!(backend.contains(&key(1)).unwrap());
        assert!(backend.put(key(2), Bytes::from_static(b"x")).is_err());
    }

    #[test]
    fn delete_releases_accounted_bytes() {
        let backend = MemoryBackend::new(10);
        backend.put(key(1), Bytes::from_static(b"1234")).unwrap();
        assert!(backend.delete(&key(1)).unwrap());
        assert!(!backend.delete(&key(1)).unwrap());
        assert_eq!(backend.used_bytes().unwrap(), 0);
    }
}
