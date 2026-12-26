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

    fn stop(&mut self) -> bool {
        self.stopped.store(true, Ordering::Relaxed);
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

fn threads(args: impl Iterator<Item = String>) -> Result<usize, u8> {
    let mut args = args;
    let mut backend = None;
    let mut count = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--backend" if backend.is_none() => backend = Some(args.next().ok_or(1u8)?),
            "--threads" if count.is_none() => {
                count = Some(args.next().ok_or(1u8)?.parse::<usize>().map_err(|_| 1u8)?)
            }
            _ => return Err(1),
        }
    }
    if !matches!(backend.as_deref().unwrap_or("auto"), "auto" | "cpu") {
        return Err(2);
    }
    match count.unwrap_or(0) {
        0 => Ok(thread::available_parallelism()
            .map_or(1, usize::from)
            .min(MAX_THREADS)),
        n if n <= MAX_THREADS => Ok(n),
        _ => Err(1),
    }
}

fn session(w: &mut impl Write, count: Result<usize, u8>) -> Result<(), u8> {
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
    let count = count?;
    send(w, 2, 0, &[1]).map_err(|_| 3u8)?;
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
                        Search::start(last, frame.data.as_slice().try_into().unwrap(), count)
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
                send(
                    w,
                    6,
                    job.id,
                    &job.hashes.load(Ordering::Relaxed).to_be_bytes(),
                )
                .map_err(|_| 3u8)?;
                job.report = Instant::now();
            }
        }
    }
}

fn main() -> std::process::ExitCode {
    let count = threads(std::env::args().skip(1));
    let mut w = io::stdout().lock();
    match session(&mut w, count) {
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
    fn preferences() {
        assert_eq!(
            threads(
                ["--backend", "cpu", "--threads", "2"]
                    .map(str::to_owned)
                    .into_iter()
            ),
            Ok(2)
        );
        assert_eq!(
            threads(["--backend", "gpu"].map(str::to_owned).into_iter()),
            Err(2)
        );
        assert_eq!(
            threads(["--threads", "257"].map(str::to_owned).into_iter()),
            Err(1)
        );
        assert!(threads(std::iter::empty()).unwrap() > 0);
    }
}
