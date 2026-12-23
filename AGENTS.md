# Repository Guidelines

## Project Structure

kvstash is a Rust 2021 workspace with a Python integration for sharing Qwen2 attention caches. Source lives under `crates/<crate>/src/`.

- `kv-types` defines cache keys. `kv-core` manages in-memory storage and eviction.
- `kv-proto` encodes wire messages. `kv-transport` frames them over TCP.
- `kv-server` runs the cache service. `kv-client` provides the async client, `examples/demo.rs`, and the `src/bin/kv-bridge.rs` executable used by Python.

See `docs/architecture.md` for request flow and `integrations/qwen/` for the Python implementation, dependencies, and integration tests.

## Build and Run

Run commands from the repository root.

1. `cargo build --locked --workspace` builds all crates, including the Python bridge, using `Cargo.lock`.
2. `cargo run -p kv-server` starts the server on `127.0.0.1:7070`. Keep it running for the demo and Python tests.
3. In another terminal, run `cargo run -p kv-client --example demo` to exercise the client.

For Qwen development, use a Python 3.12 virtual environment and run `python -m pip install -r integrations/qwen/requirements.txt`.

## Coding Style

Use four-space indentation in Rust and Python. Use `snake_case` for functions, variables, and modules, and `UpperCamelCase` for types and classes. Check Rust formatting with `cargo fmt --all -- --check` and lint with `cargo clippy --workspace --all-targets`.

## Testing

Run `cargo test --workspace` for the Rust suite or `cargo test -p kv-core` for cache changes. Place tests in the module's `#[cfg(test)]` block and name them after the expected behavior. Use `#[tokio::test]` for async cases and follow the `kv-types` proptest examples for key invariants.

Run `python integrations/qwen/test_prefill.py -v` against the local server. This `unittest` suite checks prefix reuse and the next decode step without downloading a checkpoint. Name new methods `test_<behavior>`. No numeric coverage threshold is configured.

## Commits and Pull Requests

Follow the history's short, imperative subjects with an optional crate scope, such as `feat(kv-client): add async cache client` or `docs: improve project overview`.

Describe the behavior change, link relevant issues, and list the checks you ran. For wire format changes, explain compatibility across the server, client, and Python bridge.
