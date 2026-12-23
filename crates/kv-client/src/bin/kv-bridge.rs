//! Binary stdin/stdout adapter for the CPU transformer example. Each invocation
//! uses a fresh connection, so no model or cache state survives in the adapter.
use bytes::Bytes;
use kv_client::Client;
use kv_types::{chunk_keys, ChunkKey};
use std::io::{self, Read, Write};

fn read_u32(input: &mut impl Read) -> io::Result<usize> {
    let mut bytes = [0; 4];
    input.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes) as usize)
}

fn checksum(key: ChunkKey, data: &[u8]) -> blake3::Hash {
    blake3::Hasher::new()
        .update(key.as_bytes())
        .update(data)
        .finalize()
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 3 || !matches!(args[1].as_str(), "get" | "put") {
        return Err("usage: kv-bridge get|put HOST:PORT".into());
    }
    let mut input = io::stdin().lock();
    let mut fingerprint = [0; 32];
    input.read_exact(&mut fingerprint)?;
    let block = read_u32(&mut input)?;
    let size = read_u32(&mut input)?;
    let count = read_u32(&mut input)?;
    let skip = read_u32(&mut input)?;
    // PUT_CHILD header + parent and child keys + blob length + integrity digest.
    if size == 0 || size > kv_proto::MAX_FRAME_BYTES - 77 || count > 1_048_576 {
        return Err("invalid token count or block size".into());
    }
    let tokens = (0..count)
        .map(|_| read_u32(&mut input).map(|n| n as u32))
        .collect::<io::Result<Vec<_>>>()?;
    let keys = chunk_keys(&fingerprint, &tokens, block)?;
    let suffix = keys.get(skip..).ok_or("invalid block offset")?;
    let mut parent = keys[..skip].last().copied();
    let mut client = Client::connect(&args[2]).await?;
    let mut output = io::stdout().lock();
    for &key in suffix {
        // One block per frame keeps even long prefixes within the wire limit.
        if args[1] == "get" {
            let chunks = client.get(vec![key]).await?;
            let [Some(value)] = chunks.as_slice() else {
                break;
            };
            if value.len() != size + 32 || checksum(key, &value[32..]).as_bytes() != &value[..32] {
                break;
            }
            output.write_all(&value[32..])?;
        } else {
            let mut value = vec![0; size + 32];
            let (digest, data) = value.split_at_mut(32);
            input.read_exact(data)?;
            digest.copy_from_slice(checksum(key, data).as_bytes());
            let value = Bytes::from(value);
            if let Some(previous) = parent {
                if !client.put_child(previous, key, value).await? {
                    break;
                }
            } else {
                client.put(vec![(key, value)]).await?;
            }
            parent = Some(key);
        }
    }
    output.flush()?;
    Ok(())
}
