mod opencl;
mod pow;

use pow::{CHALLENGE_SIZE, Challenge};
use std::io::{self, Read, Write};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicU64, Ordering},
    mpsc::{self, RecvTimeoutError},
};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const MAX_THREADS: usize = 256;
const POLL: Duration = Duration::from_millis(50);
const REPORT: Duration = Duration::from_millis(500);
// Below the five-second daemon deadline, and far above a healthy batch.
const STOP: Duration = Duration::from_secs(3);

struct Frame {
    kind: u8,
    id: u64,
    data: Vec<u8>,
}

fn read_frame(r: &mut impl Read) -> io::Result<Option<Frame>> {
    let mut length = [0; 4];
    if r.read(&mut length[..1])? == 0 {
        return Ok(None);
    }
    r.read_exact(&mut length[1..])?;
    let n = u32::from_be_bytes(length) as usize;
    if !(10..=10 + CHALLENGE_SIZE).contains(&n) {
        return Err(io::ErrorKind::InvalidData.into());
    }
    let mut body = vec![0; n];
    r.read_exact(&mut body)?;
    let id = u64::from_be_bytes(body[2..10].try_into().unwrap());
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

fn send(w: &mut impl Write, kind: u8, id: u64, data: &[u8]) -> io::Result<()> {
    w.write_all(&((10 + data.len()) as u32).to_be_bytes())?;
    w.write_all(&[1, kind])?;
    w.write_all(&id.to_be_bytes())?;
    w.write_all(data)?;
    w.flush()
}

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
                    if batch == 256 || solution {
                        hashes.fetch_add(batch, Ordering::Relaxed);
                        batch = 0;
                    }
                    if solution {
                        let mut result = winner.lock().unwrap();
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
                let count = (u128::MAX - start).min(opencl::BATCH as u128 - 1) as usize + 1;
                let flags = match gpu.batch(&challenge, start, count) {
                    Ok(flags) => flags,
                    Err(e) => {
                        eprintln!("OpenCL search failed: {e}");
                        return;
                    }
                };
                hashes.fetch_add(count as u64, Ordering::Relaxed);
                if let Some(index) = flags.iter().position(|x| *x == 1) {
                    let nonce = start + index as u128;
                    if !challenge.qualifies(nonce) {
                        eprintln!("OpenCL proof failed CPU verification");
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

    fn stop(&mut self) -> bool {
        self.stopped.store(true, Ordering::Relaxed);
        let at = Instant::now();
        while !self.threads.iter().all(JoinHandle::is_finished) {
            if at.elapsed() >= STOP {
                // A thread is blocked in the driver and cannot be joined. Do
                // not outlive the daemon, and do not run the exit handlers
                // of that driver: they may wait for the same operation.
                let _ = writeln!(io::stderr(), "Search did not stop; aborting");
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

impl Drop for Search {
    fn drop(&mut self) {
        self.stop();
    }
}

#[derive(Debug, PartialEq, Eq)]
struct Preferences {
    backend: String,
    threads: usize,
    device: Option<u32>,
}

fn preferences(args: impl Iterator<Item = String>) -> Result<Preferences, u8> {
    let mut args = args;
    let mut backend = None;
    let mut count = None;
    let mut device = None;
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
    })
}

enum Backend {
    Cpu(usize),
    Gpu(Arc<Mutex<opencl::Gpu>>),
}

impl Backend {
    fn select(prefs: Preferences) -> Result<Self, u8> {
        Self::select_with(prefs, opencl::Gpu::select)
    }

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
                eprintln!("OpenCL backend unavailable: {e}");
                if prefs.backend == "auto" && prefs.device.is_none() {
                    Ok(Self::Cpu(prefs.threads))
                } else {
                    Err(2)
                }
            }
        }
    }

    fn capability(&self) -> u8 {
        match self {
            Self::Cpu(_) => 1,
            Self::Gpu(_) => 2,
        }
    }

    fn start(&self, id: u64, bytes: &[u8; CHALLENGE_SIZE]) -> io::Result<Search> {
        match self {
            Self::Cpu(count) => Search::start(id, bytes, *count),
            Self::Gpu(gpu) => Search::start_gpu(id, bytes, Arc::clone(gpu)),
        }
    }
}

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

    match rx.recv() {
        Ok(Ok(Some(Frame { kind: 1, .. }))) => {}
        Ok(Ok(None)) => return Ok(()),
        _ => return Err(1),
    }
    let backend = Backend::select(prefs?)?;
    send(w, 2, 0, &[backend.capability()]).map_err(|_| 3u8)?;
    let mut active: Option<Search> = None;
    let mut last = 0;
    loop {
        let received = if active.is_some() {
            rx.recv_timeout(POLL)
        } else {
            rx.recv().map_err(|_| RecvTimeoutError::Disconnected)
        };
        match received {
            Ok(Ok(Some(frame))) => match frame.kind {
                3 if active.is_none() && frame.id > last => {
                    last = frame.id;
                    active = Some(
                        backend
                            .start(last, frame.data.as_slice().try_into().unwrap())
                            .map_err(|_| 3u8)?,
                    );
                }
                4 if frame.id <= last => {
                    if active.as_ref().is_some_and(|job| job.id == frame.id) {
                        if !active.take().unwrap().stop() {
                            return Err(3);
                        }
                    }
                }
                8 => return Ok(()),
                _ => return Err(1),
            },
            Ok(Ok(None)) => return Ok(()),
            Ok(Err(_)) | Err(RecvTimeoutError::Disconnected) => return Err(1),
            Err(RecvTimeoutError::Timeout) => {}
        }
        if let Some(job) = active.as_mut() {
            let finished = job.threads.iter().all(JoinHandle::is_finished);
            let winner = *job.winner.lock().map_err(|_| 3u8)?;
            if let Some(nonce) = winner {
                if !job.stop() {
                    return Err(3);
                }
                send(w, 5, job.id, &nonce.to_be_bytes()).map_err(|_| 3u8)?;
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
                }
            }
        }
    }
}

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
    let mut w = io::stdout().lock();
    match session(&mut w, prefs) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(code) => {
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
