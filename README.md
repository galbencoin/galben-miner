# Galben CPU miner

The miner is a standalone Rust executable for the Galben local miner
protocol v1 (see `galben-daemon/MINER-PROTOCOL.md`). It has no network,
wallet, ledger, signing or consensus responsibilities. It searches only
the public challenge and returns a nonce; Go checks and signs the block.

## Build

Rust 1.101.0, Cargo and a system linker are sufficient. There are no
external crates; the build works offline.

```sh
cargo test --offline --locked
cargo test --offline --locked --release
cargo build --offline --locked --release
```

The executable is `target/release/galben-miner` (or the equivalent
location under `CARGO_TARGET_DIR`). Start it via galbend, not as an
interactive program:

```sh
./galbend-testnet --mining --miner-path ../galben-miner/target/release/galben-miner \
  --mining-address PAYOUT_ADDRESS --miner-backend cpu --miner-threads 2
```

Replace the payout placeholder with a canonical Galben address. Use
matching testnet consensus settings on each node. See the daemon README
for the isolated genesis exception and bootstrap instructions.

The daemon forwards `--backend auto|cpu` and `--threads N` to the
worker. Both backends select CPU only. Zero (the default) uses Rust's
available parallelism, capped at 256; explicitly select 1–256 threads
to override it. The worker partitions the uint128 nonce space into
disjoint strides. It stops all threads on solution, cancellation,
shutdown or stdin EOF. There is no GPU backend.

SHA3-512 uses the FIPS 202 permutation and padding. The CPU implementation
absorbs the complete rate blocks of the immutable challenge once; only
the final rate block and one permutation are needed per nonce. It
compares digest and target lexicographically as unsigned big-endian
bytes. The Go implementation remains the independent verifier.
The protocol vector and two independent digests are regression tested.
This implementation is specific to the fixed v1 challenge size, not
a general-purpose cryptographic library.

Stdout is exclusively binary IPC. The session owner sends cumulative
STATS approximately every 500 ms while searching; galbend reports
attempts and average hashes per second at debug level. No hashes or
logs are written to the protocol stream except defined frames.

## Go interoperability and network acceptance

Build the release worker; set `GALBEN_TEST_MINER_PATH` to its absolute
path when running the daemon's Go tests. With the Galben Go workspace
and the supplied Go test script, run:

```sh
GOFLAGS="-tags=testnet -run=TestRust" bash go.test.sh
```

The tests measure hash attempts, cancel-to-replacement latency and
shutdown time, verify a returned nonce using Go SHA3-512, reject malformed
protocol requests and verify synchronized nodes with B both connected and
disconnected during production. Without the executable path these tests
skip explicitly. Hash rates are machine-dependent and are not a consensus
parameter or a guaranteed production benchmark.

## License

Released into the public domain under the Unlicense. See [LICENSE](LICENSE).
