# galben-miner

CPU and OpenCL mining worker for Galben, written in Rust.

The miner is a standalone Rust executable for the Galben local miner
protocol v1 (see `galben-daemon/MINER-PROTOCOL.md`). It has no network,
wallet, ledger, signing or consensus responsibilities. It searches only
the public challenge and returns a nonce; Go checks and signs the block.

## Build

Rust 1.101 or later, Cargo and a system linker are sufficient. There are no
external crates; the build works offline. On Linux the tests also need the
system C compiler (`cc`).

```sh
cargo test --offline --locked
cargo test --offline --locked --release
cargo build --offline --locked --release
```

### Windows build

To generate the Windows executable, build on Windows with the 64-bit MSVC
target. Install Rust 1.101 or later and Visual Studio Build Tools with the
**Desktop development with C++** workload and a Windows SDK.

Run these commands in PowerShell from the project directory:

```powershell
rustup target add x86_64-pc-windows-msvc
cargo build --offline --locked --release --target x86_64-pc-windows-msvc
```

The executable is generated at:

```text
target\x86_64-pc-windows-msvc\release\galben-miner.exe
```

For GPU mining, install a compatible vendor driver providing the system
`OpenCL.dll` runtime. CPU mining does not require OpenCL.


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

The daemon forwards `--backend auto|cpu|gpu`, `--threads N` and optionally
`--device INDEX` to the worker. CPU thread count 0 (default) uses available
parallelism, capped at 256; 1–256 explicitly overrides it. Without options
the worker uses `auto`. The CPU worker
partitions the uint128 nonce space into disjoint strides. The GPU worker
uses disjoint batches of at most 4096 consecutive nonces and never wraps.

## Flow

```text
stdin thread -> frames -> session (main thread) -> stdout
                             |
     HELLO        select the backend -> CAPABILITIES
     NEW_JOB      start a search -> STATS every 500 ms -> SOLUTION
     CANCEL_JOB   stop and join the search
     SHUTDOWN     stop, join and exit

search:  Challenge::new absorbs the fixed 2,880 bytes once
         CPU: one thread per nonce stride    GPU: batches of 4,096 nonces
```

## Ports and adapters

| Port | Direction | Adapter |
| --- | --- | --- |
| Binary protocol v1 on stdin and stdout | Inbound | `internal/mineripc` in `galben-daemon` |
| `Backend` | Internal | `Cpu`, with native threads, or `Gpu`, with OpenCL |
| OpenCL 1.2 runtime | Outbound, optional | Loaded at runtime by the `loader` module of each platform |

| File | Responsibility |
| --- | --- |
| `src/main.rs` | Protocol, options, searches and fallback to CPU |
| `src/pow.rs` | SHA3-512 with a precomputed prefix, and the target comparison |
| `src/opencl.rs` | Device selection, kernel compilation, batches and self-test |
| `src/logging.rs` | Diagnostic levels, messages and progress of the search |
| `src/search.cl` | Kernel that tests one nonce per work item |

The process opens no network port.

## Protocol example

This command performs a complete handshake with the CPU backend and then ends the session. It sends HELLO and SHUTDOWN and prints the CAPABILITIES frame:

```sh
printf '\0\0\0\012\001\001\0\0\0\0\0\0\0\0\0\0\0\012\001\010\0\0\0\0\0\0\0\0' | \
  ./target/release/galben-miner --backend cpu | od -An -tx1
```

```text
 00 00 00 0b 01 02 00 00 00 00 00 00 00 00 01
```

The last byte is the capability: 1 for CPU and 2 for GPU.

## OpenCL devices

The first GPU backend uses OpenCL C 1.2. The miner loads the system OpenCL
runtime only when needed (`libOpenCL.so.1` on Linux, system
`OpenCL.dll` on Windows). It requires a GPU device with a compatible vendor
driver, compiler and 64-bit integer support. No crates or OpenCL SDK are
needed to build the worker. Other platforms retain CPU operation;
macOS OpenCL is deprecated and is not targeted by this implementation.

List GPU indices and names independently of the daemon:

```sh
./target/release/galben-miner --list-devices
```

Use `--list-devices` alone, without other options. This diagnostic writes
names and zero-based indices to stderr, not to the binary stream. Enumeration
order depends on installed drivers; list again after changing hardware or
drivers. Only OpenCL GPU devices are listed; some may fail initialization or
the kernel self-test. If a platform cannot be enumerated, the command prints
the devices of the others and its error, and fails: the indices are not
reliable until that platform works. Request a specific device with:

```sh
./galbend-testnet --mining --miner-path ../galben-miner/target/release/galben-miner \
  --mining-address PAYOUT_ADDRESS --miner-backend gpu --miner-device 0
```

* `cpu`: does not load OpenCL.
* `gpu`: requires a usable GPU, selecting the first usable enumerated
  device if no index is specified.
* `auto`: tries GPUs in enumeration order; falls back to CPU if none
  initialize successfully and no device index was specified. A driver that
  stalls or ends the worker prevents this; galbend then selects CPU for
  its next launch.
* `--miner-device`: explicit index with auto or gpu; failure is fatal,
  never silently substituted. This includes any platform that cannot be
  enumerated, because the index could then identify another device.
  Threads only affect CPU selection.

Startup errors on stderr identify each platform or GPU that failed and
include the start of the kernel build log. galbend discards them. To read
them, send a single HELLO frame to the worker:

```sh
printf '\000\000\000\012\001\001\000\000\000\000\000\000\000\000' | \
  ./target/release/galben-miner --backend gpu >/dev/null
```

Every diagnostic on stderr starts with `[miner]`, except the output of
`--list-devices`. `--log-level` accepts `error`, `warn` (the default), `info`
and `debug`. Info adds the selected backend, the solutions and the progress of
the search every 10 seconds, and debug adds each job and the steps of the
OpenCL startup. `effort_percent` compares the attempts since the last solution
with the average that one needs, so it can exceed 100. galbend does not set
this option.

The selected device compiles the kernel and verifies protocol vectors
against CPU before reporting GPU capability. Each batch also compares
its first digest and result with CPU, verifies any reported winner on CPU,
and Go performs independent block validation. The GPU uses byte buffers for
state, target, nonce and flags, avoiding device byte-order assumptions.
Cancellation, shutdown and EOF stop dispatching further batches and
join the current search; an in-flight GPU batch cannot be preempted. If
the search does not stop within three seconds, the worker aborts without
waiting for the driver.
The existing daemon timeouts abort an unresponsive driver, including
a cold compiler that exceeds the handshake deadline. No change to
chain consensus, difficulty or synchronization policy is required.

SHA3-512 uses the FIPS 202 permutation and padding. The CPU implementation
absorbs the complete rate blocks of the immutable challenge once; only
the final rate block and one permutation are needed per nonce. It
compares digest and target lexicographically as unsigned big-endian
bytes. The Go implementation remains the independent verifier.
The protocol vector and two independent digests are regression tested.
This implementation is specific to the fixed v1 challenge size, not
a general-purpose cryptographic library.

Stdout is exclusively binary IPC. The session owner sends cumulative
STATS approximately every 500 ms while the count increases; a blocked
driver sends none, so the daemon read timeout expires. galbend reports
attempts and average hashes per second at debug level. No hashes or
logs are written to the protocol stream except defined frames.

## Go interoperability and network acceptance

Build the release worker; set `GALBEN_TEST_MINER_PATH` to its absolute
path when running the daemon's Go tests. Run from `galben-daemon`:

```sh
GALBEN_TEST_MINER_PATH=/absolute/path/galben-miner \
  go test -tags testnet -count=1 -v -run '^TestRust' ./internal/...
```

The CPU and simulated IPC tests measure hash attempts, cancel-to-replacement
latency and shutdown time, verify a returned nonce using Go SHA3-512, reject
malformed protocol requests and verify synchronized nodes with B both
connected and disconnected during production. Without the executable path
these tests skip explicitly. `TestRustAutoSelection` also checks that `auto`
selects CPU when `GALBEN_TEST_NO_GPU=1` is set. Hash rates are
machine-dependent and are not a consensus parameter or a guaranteed production
benchmark.

### Simulation versus physical GPU tests

On Linux, the normal Rust suite builds a small test-only C shared library
with the system C compiler. It simulates the OpenCL API and executes the
identical kernel as scalar C work items. This tests the host ABI, buffers,
nonce carries, comparison, selection, cancellation and solution validation,
not a GPU driver or OpenCL compiler. `tests/session.rs` runs the worker
executable over its protocol, with CPU and with variants of that library
that fail or block at a fixed point. The production executable loads the
test library only there, through `LD_LIBRARY_PATH`.

On a machine with a real GPU, list devices and run the explicitly ignored
Rust hardware test, followed by the same Go protocol and network tests
against the GPU backend:

```sh
GALBEN_TEST_OPENCL_DEVICE=0 cargo test --offline --locked --release real_opencl_device -- --ignored --nocapture
```

From galben-daemon with the release worker path and selected index:

```sh
GALBEN_TEST_MINER_PATH=/absolute/path/galben-miner GALBEN_TEST_OPENCL_DEVICE=0 \
  go test -tags testnet -count=1 -v -run '^TestRustOpenCL' ./internal/...
```

The physical GPU tests have not been verified on real hardware yet.
OpenCL device/compiler compatibility, GPU throughput, energy consumption
and cancellation latency must be measured on actual representative GPUs.
GPU acceleration may concentrate mining power among hardware owners;
supporting multiple vendors and retaining CPU availability reduces vendor
lock-in but does not guarantee equal hash rates or decentralization.

## License

Released into the public domain under the Unlicense. See [LICENSE](LICENSE).
