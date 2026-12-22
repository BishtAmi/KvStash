use kv_core::{MemoryBackend, StorageBackend};
use kv_proto::{Request, RequestFrame, Response, ResponseFrame};
use kv_transport::{read_frame, write_frame};
use std::io;
use std::sync::Arc;
use tokio::net::{TcpListener, TcpStream};

fn handle(store: &MemoryBackend, request: Request) -> Result<Response, kv_core::BackendError> {
    match request {
        Request::Lookup(keys) => {
            let mut hits = 0u32;
            for key in keys {
                if store.contains(&key)? {
                    hits += 1;
                } else {
                    break;
                }
            }
            Ok(Response::Hits(hits))
        }
        Request::Put(entries) => {
            for (key, value) in entries {
                store.put(key, value)?;
            }
            Ok(Response::Ok)
        }
        Request::PutChild { parent, key, value } => {
            if store.put_child(parent, key, value)? {
                Ok(Response::Ok)
            } else {
                Ok(Response::Skipped)
            }
        }
        Request::Get(keys) => {
            let chunks = keys
                .iter()
                .map(|key| store.get(key))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(Response::Chunks(chunks))
        }
        Request::Delete(keys) => {
            let mut deleted = 0u32;
            for key in keys {
                if store.delete(&key)? {
                    deleted += 1;
                }
            }
            Ok(Response::Deleted(deleted))
        }
        Request::Stats => Ok(Response::Stats {
            used_bytes: store.used_bytes()?,
        }),
    }
}

async fn serve_connection(mut socket: TcpStream, store: Arc<MemoryBackend>) -> io::Result<()> {
    while let Some(body) = read_frame(&mut socket).await? {
        let request = match RequestFrame::decode(body) {
            Ok(request) => request,
            Err(error) => {
                tracing::warn!("invalid request frame: {error}");
                return Err(io::Error::new(io::ErrorKind::InvalidData, error));
            }
        };

        let request_id = request.request_id;
        let response = match handle(&store, request.request) {
            Ok(response) => response,
            Err(error) => Response::Error(error.to_string()),
        };
        let body = ResponseFrame {
            request_id,
            response,
        }
        .encode()
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
        write_frame(&mut socket, &body).await?;
    }
    Ok(())
}

fn parse_capacity() -> Result<u64, String> {
    let mut args = std::env::args().skip(1);
    let mut capacity = 1_u64 << 30;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--capacity-bytes" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--capacity-bytes requires an integer".to_owned())?;
                capacity = value
                    .parse()
                    .map_err(|_| format!("invalid capacity in bytes: {value}"))?;
            }
            "--help" | "-h" => {
                println!("kv-server [--capacity-bytes N]\nDefault capacity: 1 GiB");
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok(capacity)
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt::init();
    let capacity =
        parse_capacity().map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error))?;
    let store = Arc::new(MemoryBackend::new(capacity));
    let listener = TcpListener::bind("127.0.0.1:7070").await?;
    tracing::info!(
        address = "127.0.0.1:7070",
        capacity_bytes = capacity,
        "kv-server listening"
    );

    loop {
        let (socket, address) = listener.accept().await?;
        let store = Arc::clone(&store);
        tokio::spawn(async move {
            if let Err(error) = serve_connection(socket, store).await {
                tracing::warn!(%address, %error, "connection ended");
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::handle;
    use bytes::Bytes;
    use kv_core::{MemoryBackend, StorageBackend};
    use kv_proto::{Request, Response};
    use kv_types::{chunk_keys, ChunkKey};

    fn abc() -> Vec<ChunkKey> {
        chunk_keys(b"model", &[1, 2, 3], 1).unwrap()
    }

    #[test]
    fn lookup_counts_only_the_cached_prefix_for_every_three_token_pattern() {
        let keys = abc();
        for (cached, expected_hits) in [
            ([false, false, false], 0),
            ([false, false, true], 0),
            ([false, true, false], 0),
            ([false, true, true], 0),
            ([true, false, false], 1),
            ([true, false, true], 1),
            ([true, true, false], 2),
            ([true, true, true], 3),
        ] {
            let store = MemoryBackend::new(3);
            for (&key, present) in keys.iter().zip(cached) {
                if present {
                    store.put(key, Bytes::from_static(b"x")).unwrap();
                }
            }
            assert_eq!(
                handle(&store, Request::Lookup(keys.clone())).unwrap(),
                Response::Hits(expected_hits),
                "cached [A, B, C] = {cached:?}"
            );
        }
    }

    #[test]
    fn refilling_missing_b_restores_the_prefix_without_rewriting_c() {
        let store = MemoryBackend::new(10);
        let keys = abc();
        let a = Bytes::from_static(b"A");
        let b = Bytes::from_static(b"B");
        let c = Bytes::from_static(b"C");
        store.put(keys[0], a.clone()).unwrap();
        store.put(keys[1], b.clone()).unwrap();
        store.put(keys[2], c.clone()).unwrap();
        store.delete(&keys[1]).unwrap();

        assert_eq!(
            handle(&store, Request::Lookup(keys.clone())).unwrap(),
            Response::Hits(1)
        );
        assert_eq!(
            handle(&store, Request::Get(keys.clone())).unwrap(),
            Response::Chunks(vec![Some(a), None, Some(c)])
        );

        store.put(keys[1], b).unwrap();
        assert_eq!(
            handle(&store, Request::Lookup(keys)).unwrap(),
            Response::Hits(3)
        );
    }

    #[test]
    fn full_chain_keeps_a_and_b_when_c_cannot_fit() {
        let store = MemoryBackend::new(2);
        let keys = abc();
        store.put(keys[0], Bytes::from_static(b"A")).unwrap();
        let write = |i: usize| {
            handle(
                &store,
                Request::PutChild {
                    parent: keys[i - 1],
                    key: keys[i],
                    value: Bytes::from_static(b"x"),
                },
            )
            .unwrap()
        };
        assert_eq!(write(1), Response::Ok);
        store.get(&keys[0]).unwrap();
        assert_eq!(write(2), Response::Skipped);
        assert!(!store.contains(&keys[2]).unwrap());
        assert_eq!(
            handle(&store, Request::Lookup(keys)).unwrap(),
            Response::Hits(2)
        );
    }

    #[test]
    fn independent_writes_still_use_plain_lru() {
        let store = MemoryBackend::new(2);
        let keys = abc();
        store.put(keys[0], Bytes::from_static(b"A")).unwrap();
        store.put(keys[1], Bytes::from_static(b"B")).unwrap();
        // Reading A makes B the least recently used entry.
        store.get(&keys[0]).unwrap();
        store.put(keys[2], Bytes::from_static(b"C")).unwrap();

        assert!(!store.contains(&keys[1]).unwrap());
        assert!(store.contains(&keys[2]).unwrap());
        assert_eq!(
            handle(&store, Request::Lookup(keys)).unwrap(),
            Response::Hits(1)
        );
    }
}
