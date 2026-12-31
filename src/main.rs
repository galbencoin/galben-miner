// Mining worker for the Galben daemon. It reads frames from stdin, searches
// for a nonce and writes the results to stdout. See MINER-PROTOCOL.md in
// galben-daemon.
mod logging;
mod opencl;
mod pow;

use logging::{Level, Meter, log};
use pow::{CHALLENGE_SIZE, Challenge};
use std::io::{self, Read, Write};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicU64, Ordering},
    mpsc::{self, RecvTimeoutError},
};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

// Limits and intervals of the worker.
const MAX_THREADS: usize = 256;
const POLL: Duration = Duration::from_millis(50);
const REPORT: Duration = Duration::from_millis(500);
// Below the five-second daemon deadline, and far above a healthy batch.
const STOP: Duration = Duration::from_secs(3);

// Message received from the daemon.
struct Frame {
    kind: u8,
    id: u64,
    data: Vec<u8>,
}

// Reads one frame. It returns None only if the stream ends between frames.
fn read_frame(r: &mut impl Read) -> io::Result<Option<Frame>> {
    let mut length = [0; 4];
    if r.read(&mut length[..1])? == 0 {
        return Ok(None);
    }
    // The first byte is read apart to tell a clean end from a truncated
    // frame.
    r.read_exact(&mut length[1..])?;
    let n = u32::from_be_bytes(length) as usize;
    if !(10..=10 + CHALLENGE_SIZE).contains(&n) {
        return Err(io::ErrorKind::InvalidData.into());
    }
    let mut body = vec![0; n];
    r.read_exact(&mut body)?;
    let id = u64::from_be_bytes(body[2..10].try_into().unwrap());
    // Accept only the messages that the daemon can send, with their exact
    // size.
    let valid = match body[1] {
        1 | 8 => id == 0 && n == 10,
        3 => id != 0 && n == 10 + CHALLENGE_SIZE,
        4 => id != 0 && n == 10,
        _ => false,
    };
    if body[0] != 1 || !valid {
        return Err(io::ErrorKind::InvalidData.into());
    }
    Ok(Some(Frame {
        kind: body[1],
        id,
        data: body.split_off(10),
    }))
}

// Writes one complete frame and flushes it, since the daemon is waiting for
// it.
fn send(w: &mut impl Write, kind: u8, id: u64, data: &[u8]) -> io::Result<()> {
    w.write_all(&((10 + data.len()) as u32).to_be_bytes())?;
    w.write_all(&[1, kind])?;
    w.write_all(&id.to_be_bytes())?;
    w.write_all(data)?;
    w.flush()
}

// Search in progress. The threads share the stop flag, the counter and the
// winner.
struct Search {
    id: u64,
    stopped: Arc<AtomicBool>,
    hashes: Arc<AtomicU64>,
    winner: Arc<Mutex<Option<u128>>>,
    threads: Vec<JoinHandle<()>>,
    report: Instant,
    reported: u64,
}

impl Search {
    // Starts one CPU thread per stride. Thread i tries the nonces i, i +
    // count, i + 2 * count and so on, so no nonce is tried twice.
    fn start(id: u64, bytes: &[u8; CHALLENGE_SIZE], count: usize) -> io::Result<Self> {
        let challenge = Arc::new(Challenge::new(bytes));
        let mut search = Self {
            id,
            stopped: Arc::new(AtomicBool::new(false)),
            hashes: Arc::new(AtomicU64::new(0)),
            winner: Arc::new(Mutex::new(None)),
            threads: Vec::new(),
            report: Instant::now(),
            reported: 0,
        };
        for index in 0..count {
            let (challenge, stopped, hashes, winner) = (
                Arc::clone(&challenge),
                Arc::clone(&search.stopped),
                Arc::clone(&search.hashes),
                Arc::clone(&search.winner),
            );
            let handle = thread::Builder::new().spawn(move || {
                let mut nonce = index as u128;
                let mut batch = 0;
                while !stopped.load(Ordering::Relaxed) {
                    let solution = challenge.qualifies(nonce);
                    batch += 1;
                    // Update the shared counter once per batch to avoid
                    // contention.
                    if batch == 256 || solution {
                        hashes.fetch_add(batch, Ordering::Relaxed);
                        batch = 0;
                    }
                    if solution {
                        let mut result = winner.lock().unwrap();
                        // Only the first thread that stops the search records
                        // its nonce.
                        if !stopped.swap(true, Ordering::Relaxed) {
                            *result = Some(nonce);
                        }
                        break;
                    }
                    let Some(next) = nonce.checked_add(count as u128) else {
                        break;
                    };
                    nonce = next;
                }
                hashes.fetch_add(batch, Ordering::Relaxed);
            })?;
            search.threads.push(handle);
        }
        Ok(search)
    }

    // Starts a single thread that sends consecutive batches to the GPU.
    fn start_gpu(
        id: u64,
        bytes: &[u8; CHALLENGE_SIZE],
        gpu: Arc<Mutex<opencl::Gpu>>,
    ) -> io::Result<Self> {
        let challenge = Challenge::new(bytes);
        let mut search = Self {
            id,
            stopped: Arc::new(AtomicBool::new(false)),
            hashes: Arc::new(AtomicU64::new(0)),
            winner: Arc::new(Mutex::new(None)),
            threads: Vec::new(),
            report: Instant::now(),
            reported: 0,
        };
        let (stopped, hashes, winner) = (
            Arc::clone(&search.stopped),
            Arc::clone(&search.hashes),
            Arc::clone(&search.winner),
        );
        let handle = thread::Builder::new().spawn(move || {
            let mut gpu = gpu.lock().unwrap();
            let mut start = 0u128;
            while !stopped.load(Ordering::Relaxed) {
                // The last batch can be shorter, because the nonce never
                // wraps.
                let count = (u128::MAX - start).min(opencl::BATCH as u128 - 1) as usize + 1;
                let flags = match gpu.batch(&challenge, start, count) {
                    Ok(flags) => flags,
                    Err(e) => {
                        log!(Error, "OpenCL search failed: {e}");
                        return;
                    }
                };
                hashes.fetch_add(count as u64, Ordering::Relaxed);
                if let Some(index) = flags.iter().position(|x| *x == 1) {
                    let nonce = start + index as u128;
                    // Never trust the device. The CPU repeats the winning
                    // hash.
                    if !challenge.qualifies(nonce) {
                        log!(Error, "OpenCL proof failed CPU verification");
                        return;
                    }
                    let mut result = winner.lock().unwrap();
                    if !stopped.swap(true, Ordering::Relaxed) {
                        *result = Some(nonce);
                    }
                    return;
                }
                let Some(next) = start.checked_add(count as u128) else {
                    return;
                };
                start = next;
            }
        })?;
        search.threads.push(handle);
        Ok(search)
    }

    // Stops every thread and waits for them. It returns false if any of them
    // failed.
    fn stop(&mut self) -> bool {
        self.stopped.store(true, Ordering::Relaxed);
        let at = Instant::now();
        while !self.threads.iter().all(JoinHandle::is_finished) {
            if at.elapsed() >= STOP {
                // A thread is blocked in the driver and cannot be joined. Do
                // not outlive the daemon, and do not run the exit handlers
                // of that driver: they may wait for the same operation.
                log!(Error, "Search did not stop; aborting");
                std::process::abort();
            }
            thread::sleep(Duration::from_millis(1));
        }
        let mut ok = true;
        for thread in self.threads.drain(..) {
            ok &= thread.join().is_ok();
        }
        ok
    }
}

// A search that goes out of scope always stops its threads.
impl Drop for Search {
    fn drop(&mut self) {
        self.stop();
    }
}

// Options received on the command line.
#[derive(Debug, PartialEq, Eq)]
struct Preferences {
    backend: String,
    threads: usize,
    device: Option<u32>,
    level: Level,
}

// Parses the options. The error is the code that will be sent to the daemon.
fn preferences(args: impl Iterator<Item = String>) -> Result<Preferences, u8> {
    let mut args = args;
    let mut backend = None;
    let mut count = None;
    let mut device = None;
    let mut level = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--backend" if backend.is_none() => backend = Some(args.next().ok_or(1u8)?),
            "--threads" if count.is_none() => {
                count = Some(args.next().ok_or(1u8)?.parse::<usize>().map_err(|_| 1u8)?)
            }
            "--device" if device.is_none() => {
                let raw = args.next().ok_or(1u8)?;
                if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(1);
                }
                device = Some(raw.parse::<u32>().map_err(|_| 1u8)?);
            }
            "--log-level" if level.is_none() => {
                level = Some(Level::parse(&args.next().ok_or(1u8)?).ok_or(1u8)?)
            }
            _ => return Err(1),
        }
    }
    let backend = backend.unwrap_or_else(|| "auto".into());
    if !matches!(backend.as_str(), "auto" | "cpu" | "gpu") {
        return Err(2);
    }
    if backend == "cpu" && device.is_some() {
        return Err(1);
    }
    // Zero selects the parallelism available on this machine.
    let threads = match count.unwrap_or(0) {
        0 => thread::available_parallelism()
            .map_or(1, usize::from)
            .min(MAX_THREADS),
        n if n <= MAX_THREADS => n,
        _ => return Err(1),
    };
    Ok(Preferences {
        backend,
        threads,
        device,
        level: level.unwrap_or(Level::Warn),
    })
}

// Selected backend. The mutex gives the GPU to one search at a time.
enum Backend {
    Cpu(usize),
    Gpu(Arc<Mutex<opencl::Gpu>>),
}

impl Backend {
    // Opens the requested backend. Only auto without a device can fall back
    // to CPU.
    fn select(prefs: Preferences) -> Result<Self, u8> {
        Self::select_with(prefs, opencl::Gpu::select)
    }

    // Same as select, with a replaceable GPU selection for the tests.
    fn select_with(
        prefs: Preferences,
        select: impl FnOnce(Option<u32>) -> Result<opencl::Gpu, String>,
    ) -> Result<Self, u8> {
        if prefs.backend == "cpu" {
            return Ok(Self::Cpu(prefs.threads));
        }
        match select(prefs.device) {
            Ok(gpu) => Ok(Self::Gpu(Arc::new(Mutex::new(gpu)))),
            Err(e) => {
                if prefs.backend == "auto" && prefs.device.is_none() {
                    log!(Warn, "OpenCL backend unavailable: {e}");
                    Ok(Self::Cpu(prefs.threads))
                } else {
                    log!(Error, "OpenCL backend unavailable: {e}");
                    Err(2)
                }
            }
        }
    }

    // Value of the CAPABILITIES message.
    fn capability(&self) -> u8 {
        match self {
            Self::Cpu(_) => 1,
            Self::Gpu(_) => 2,
        }
    }

    // Starts a search for one job.
    fn start(&self, id: u64, bytes: &[u8; CHALLENGE_SIZE]) -> io::Result<Search> {
        match self {
            Self::Cpu(count) => Search::start(id, bytes, *count),
            Self::Gpu(gpu) => Search::start_gpu(id, bytes, Arc::clone(gpu)),
        }
    }
}

// Runs the protocol until the daemon closes it. The error is the code to
// report.
fn session(w: &mut impl Write, prefs: Result<Preferences, u8>) -> Result<(), u8> {
    // Only this thread writes stdout. The input thread may block on stdin;
    // returning from main ends the process after all search threads join.
    let (tx, rx) = mpsc::sync_channel(8);
    thread::Builder::new()
        .spawn(move || {
            let mut r = io::stdin().lock();
            loop {
                let frame = read_frame(&mut r);
                let done = !matches!(frame, Ok(Some(_)));
                if tx.send(frame).is_err() || done {
                    break;
                }
            }
        })
        .map_err(|_| 3u8)?;

    // The first message must be HELLO.
    match rx.recv() {
        Ok(Ok(Some(Frame { kind: 1, .. }))) => {}
        Ok(Ok(None)) => return Ok(()),
        _ => return Err(1),
    }
    let opened = Instant::now();
    let backend = Backend::select(prefs?)?;
    let startup = opened.elapsed().as_millis();
    match &backend {
        Backend::Cpu(threads) => log!(Info, "CPU backend selected threads={threads}"),
        Backend::Gpu(_) => log!(Info, "GPU backend selected startup_ms={startup}"),
    }
    send(w, 2, 0, &[backend.capability()]).map_err(|_| 3u8)?;
    let mut active: Option<Search> = None;
    let mut last = 0;
    let mut meter = Meter::new();
    loop {
        // While a search is active, wake up regularly to report its progress.
        let received = if active.is_some() {
            rx.recv_timeout(POLL)
        } else {
            rx.recv().map_err(|_| RecvTimeoutError::Disconnected)
        };
        match received {
            Ok(Ok(Some(frame))) => match frame.kind {
                // NEW_JOB: only one search at a time, with increasing
                // identifiers.
                3 if active.is_none() && frame.id > last => {
                    last = frame.id;
                    active = Some(
                        backend
                            .start(last, frame.data.as_slice().try_into().unwrap())
                            .map_err(|_| 3u8)?,
                    );
                    meter.begin(last, &frame.data);
                }
                // CANCEL_JOB: ignore it if the job has already finished.
                4 if frame.id <= last => {
                    if active.as_ref().is_some_and(|job| job.id == frame.id) {
                        let mut job = active.take().unwrap();
                        if !job.stop() {
                            return Err(3);
                        }
                        meter.cancelled(job.id, job.hashes.load(Ordering::Relaxed));
                    }
                }
                // SHUTDOWN: the active search stops when it goes out of
                // scope.
                8 => return Ok(()),
                _ => return Err(1),
            },
            Ok(Ok(None)) => return Ok(()),
            Ok(Err(_)) | Err(RecvTimeoutError::Disconnected) => return Err(1),
            Err(RecvTimeoutError::Timeout) => {}
        }
        // Report the result or the progress of the active search.
        if let Some(job) = active.as_mut() {
            let finished = job.threads.iter().all(JoinHandle::is_finished);
            let winner = *job.winner.lock().map_err(|_| 3u8)?;
            if let Some(nonce) = winner {
                if !job.stop() {
                    return Err(3);
                }
                send(w, 5, job.id, &nonce.to_be_bytes()).map_err(|_| 3u8)?;
                meter.solved(job.id, job.hashes.load(Ordering::Relaxed));
                active = None;
            } else if finished {
                // No solution and no search threads left: fail rather than
                // report a permanently idle job as healthy.
                return Err(3);
            } else if job.report.elapsed() >= REPORT {
                // Report only progress. A blocked driver then exceeds the
                // daemon read deadline instead of appearing healthy.
                let hashes = job.hashes.load(Ordering::Relaxed);
                if hashes > job.reported {
                    send(w, 6, job.id, &hashes.to_be_bytes()).map_err(|_| 3u8)?;
                    job.report = Instant::now();
                    job.reported = hashes;
                    meter.progress(job.id, hashes);
                }
            }
        }
    }
}

// The diagnostic option is separate from the protocol.
fn main() -> std::process::ExitCode {
    if std::env::args().skip(1).eq(["--list-devices"]) {
        return match opencl::list() {
            Ok(()) => std::process::ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("{e}");
                std::process::ExitCode::FAILURE
            }
        };
    }
    let prefs = preferences(std::env::args().skip(1));
    if let Ok(prefs) = &prefs {
        logging::set_level(prefs.level);
    }
    let mut w = io::stdout().lock();
    match session(&mut w, prefs) {
        Ok(()) => {
            log!(Info, "Session closed");
            std::process::ExitCode::SUCCESS
        }
        Err(code) => {
            log!(Info, "Session failed code={code}");
            let _ = send(&mut w, 7, 0, &[code]);
            std::process::ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_vectors() {
        let mut output = Vec::new();
        send(&mut output, 4, 1, &[]).unwrap();
        assert_eq!(output, [0, 0, 0, 10, 1, 4, 0, 0, 0, 0, 0, 0, 0, 1]);
        let frame = read_frame(&mut output.as_slice()).unwrap().unwrap();
        assert_eq!((frame.kind, frame.id), (4, 1));
        assert!(read_frame(&mut &output[..8]).is_err());
        output[4] = 2;
        assert!(read_frame(&mut output.as_slice()).is_err());
    }

    #[test]
    fn threads_search_disjoint_nonces() {
        // With two threads, one searches even and the other odd nonces. Both
        // must win some of the races.
        let mut raw = [0; CHALLENGE_SIZE];
        raw[2862] = 16;
        let mut parities = [false; 2];
        for id in 1..=500u64 {
            raw[..8].copy_from_slice(&id.to_be_bytes());
            let mut search = Search::start(id, &raw, 2).unwrap();
            while !search.threads.iter().all(JoinHandle::is_finished) {
                thread::sleep(Duration::from_millis(1));
            }
            assert!(search.stop());
            let nonce = search.winner.lock().unwrap().unwrap();
            assert!(Challenge::new(&raw).qualifies(nonce));
            parities[(nonce % 2) as usize] = true;
            if parities == [true; 2] {
                return;
            }
        }
        panic!("a search thread never won: {parities:?}");
    }

    #[test]
    fn preferences_and_fallback() {
        let parse = |args: &[&str]| super::preferences(args.iter().map(|s| s.to_string()));
        assert_eq!(
            parse(&["--backend", "cpu", "--threads", "2"])
                .unwrap()
                .threads,
            2
        );
        assert_eq!(parse(&["--backend", "unknown"]), Err(2));
        assert_eq!(parse(&["--threads", "257"]), Err(1));
        assert_eq!(parse(&["--backend", "cpu", "--device", "0"]), Err(1));
        assert_eq!(parse(&["--device", "-1"]), Err(1));
        assert_eq!(parse(&["--device", "4294967296"]), Err(1));
        assert_eq!(parse(&["--device", "0"]).unwrap().device, Some(0));
        assert_eq!(parse(&[]).unwrap().level, Level::Warn);
        assert_eq!(parse(&["--log-level", "info"]).unwrap().level, Level::Info);
        assert_eq!(parse(&["--log-level", "unknown"]), Err(1));
        assert_eq!(parse(&["--log-level"]), Err(1));
        let missing = |_| Err("no device".into());
        assert_eq!(
            Backend::select_with(parse(&[]).unwrap(), missing)
                .unwrap()
                .capability(),
            1
        );
        assert!(matches!(
            Backend::select_with(parse(&["--backend", "gpu"]).unwrap(), missing),
            Err(2)
        ));
        assert!(matches!(
            Backend::select_with(parse(&["--device", "0"]).unwrap(), missing),
            Err(2)
        ));
        assert_eq!(
            Backend::select_with(parse(&["--backend", "cpu"]).unwrap(), |_| panic!(
                "CPU must not load GPU"
            ))
            .unwrap()
            .capability(),
            1
        );
    }
}
