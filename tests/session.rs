// Runs the real executable over its binary protocol. The Linux tests also
// load the OpenCL simulation, with one injected driver fault per library.
use std::io::{Read, Write};
use std::process::{Child, ChildStdin, Command, ExitStatus, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::thread;
use std::time::{Duration, Instant};

const HELLO: u8 = 1;
const CAPABILITIES: u8 = 2;
const NEW_JOB: u8 = 3;
const CANCEL_JOB: u8 = 4;
const SOLUTION: u8 = 5;
const STATS: u8 = 6;
const ERROR: u8 = 7;
const SHUTDOWN: u8 = 8;

// Both the daemon deadline and a bound for a failing test.
const DEADLINE: Duration = Duration::from_secs(5);

type Frame = (u8, u64, Vec<u8>);

struct Worker {
    child: Child,
    input: Option<ChildStdin>,
    frames: Receiver<Frame>,
}

impl Worker {
    fn start(args: &[&str], library: &str) -> Self {
        let mut child = Command::new(env!("CARGO_BIN_EXE_galben-miner"))
            .args(args)
            .env_clear()
            .env("LD_LIBRARY_PATH", library)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut output = child.stdout.take().unwrap();
        let (tx, frames) = mpsc::channel();
        thread::spawn(move || {
            let mut length = [0; 4];
            while output.read_exact(&mut length).is_ok() {
                let mut body = vec![0; u32::from_be_bytes(length) as usize];
                output.read_exact(&mut body).expect("truncated frame");
                assert_eq!(body[0], 1);
                let id = u64::from_be_bytes(body[2..10].try_into().unwrap());
                if tx.send((body[1], id, body.split_off(10))).is_err() {
                    break;
                }
            }
        });
        let input = child.stdin.take();
        let mut worker = Self {
            child,
            input,
            frames,
        };
        worker.send(HELLO, 0, &[]);
        worker
    }

    fn send(&mut self, kind: u8, id: u64, data: &[u8]) {
        let mut frame = ((10 + data.len()) as u32).to_be_bytes().to_vec();
        frame.extend([1, kind]);
        frame.extend(id.to_be_bytes());
        frame.extend(data);
        self.input.as_mut().unwrap().write_all(&frame).unwrap();
    }

    fn next(&self) -> Frame {
        self.frames.recv_timeout(DEADLINE).expect("no frame")
    }

    // Skips progress of the given job and of the jobs before it.
    fn result(&self, id: u64) -> Frame {
        loop {
            let frame = self.next();
            if frame.0 != STATS || frame.1 > id {
                return frame;
            }
        }
    }

    fn stats(&self, id: u64) -> u64 {
        let (kind, job, data) = self.next();
        assert_eq!((kind, job), (STATS, id));
        u64::from_be_bytes(data.try_into().unwrap())
    }

    fn close(&mut self) {
        self.input = None;
    }

    // Returns the exit status, unread frames and diagnostics.
    fn wait(mut self) -> (ExitStatus, Vec<Frame>, String) {
        let at = Instant::now();
        let status = loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                break status;
            }
            assert!(at.elapsed() < DEADLINE, "worker still running");
            thread::sleep(Duration::from_millis(5));
        };
        let mut errors = String::new();
        let mut stderr = self.child.stderr.take().unwrap();
        stderr.read_to_string(&mut errors).unwrap();
        (status, self.frames.iter().collect(), errors)
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

// Every nonce qualifies with target 255, and none with target 0.
fn challenge(target: u8) -> Vec<u8> {
    let mut raw = vec![0; 2925];
    raw[2861..].fill(target);
    raw
}

fn cpu() -> Worker {
    let worker = Worker::start(&["--backend", "cpu", "--threads", "2"], "");
    assert_eq!(worker.next(), (CAPABILITIES, 0, vec![1]));
    worker
}

#[test]
fn job_sequence() {
    let mut worker = cpu();
    worker.send(NEW_JOB, 1, &challenge(0));
    let first = worker.stats(1);
    assert!(first > 0 && worker.stats(1) > first);
    worker.send(CANCEL_JOB, 1, &[]);
    worker.send(NEW_JOB, 2, &challenge(255));
    let (kind, id, nonce) = worker.result(2);
    assert_eq!((kind, id, nonce.len()), (SOLUTION, 2, 16));
    // The solution crossed this cancellation.
    worker.send(CANCEL_JOB, 2, &[]);
    worker.send(NEW_JOB, 5, &challenge(0));
    // A stale cancellation must not stop the new search.
    worker.send(CANCEL_JOB, 1, &[]);
    let first = worker.stats(5);
    assert!(worker.stats(5) > first);
    worker.send(SHUTDOWN, 0, &[]);
    let (status, frames, _) = worker.wait();
    assert!(status.success());
    assert!(frames.iter().all(|f| (f.0, f.1) == (STATS, 5)));
}

#[test]
fn diagnostics_by_level() {
    for (level, expected) in [
        ("debug", &["Search started", "Solution found"][..]),
        ("info", &["Solution found"]),
        ("warn", &[]),
    ] {
        let args = ["--backend", "cpu", "--threads", "1", "--log-level", level];
        let mut worker = Worker::start(&args, "");
        assert_eq!(worker.next(), (CAPABILITIES, 0, vec![1]));
        worker.send(NEW_JOB, 1, &challenge(255));
        assert_eq!(worker.result(1).0, SOLUTION);
        worker.send(SHUTDOWN, 0, &[]);
        let (status, _, errors) = worker.wait();
        assert!(status.success());
        assert!(errors.lines().all(|line| line.starts_with("[miner] ")));
        let found = ["Search started", "Solution found"]
            .into_iter()
            .filter(|message| errors.contains(message));
        assert_eq!(found.collect::<Vec<_>>(), expected, "{errors}");
    }
}

#[test]
fn end_of_input_stops_the_search() {
    let mut worker = cpu();
    worker.send(NEW_JOB, 1, &challenge(0));
    worker.stats(1);
    worker.close();
    let (status, frames, _) = worker.wait();
    assert!(status.success());
    assert!(frames.iter().all(|f| f.0 == STATS));
}

#[test]
fn invalid_sequences() {
    // A job over an active one, a repeated job, a future cancellation.
    for (target, kind, id) in [(0, NEW_JOB, 4), (255, NEW_JOB, 3), (0, CANCEL_JOB, 4)] {
        let mut worker = cpu();
        worker.send(NEW_JOB, 3, &challenge(target));
        if target == 255 {
            assert_eq!(worker.result(3).0, SOLUTION);
        }
        let data = if kind == NEW_JOB {
            challenge(0)
        } else {
            Vec::new()
        };
        worker.send(kind, id, &data);
        assert_eq!(worker.result(3), (ERROR, 0, vec![1]));
        assert!(!worker.wait().0.success());
    }
}

#[cfg(target_os = "linux")]
mod opencl {
    use super::*;
    use std::path::PathBuf;
    use std::sync::mpsc::RecvTimeoutError;

    struct Driver(PathBuf);

    impl Driver {
        fn new(label: &str, faults: &[&str]) -> Self {
            let name = format!("galben-session-{}-{label}", std::process::id());
            let base = std::env::temp_dir().join(name);
            std::fs::create_dir_all(&base).unwrap();
            let status = Command::new("cc")
                .args(["-shared", "-fPIC", "-std=c11", "-O2"])
                .args(faults.iter().map(|fault| format!("-DSIM_{fault}")))
                .arg(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/opencl_sim.c"))
                .arg("-o")
                .arg(base.join("libOpenCL.so.1"))
                .status()
                .unwrap();
            assert!(status.success());
            Self(base)
        }

        fn worker(&self, args: &[&str]) -> Worker {
            Worker::start(args, self.0.to_str().unwrap())
        }

        // Returns the first frame and the diagnostics of a complete start.
        fn select(&self, args: &[&str]) -> (Frame, String) {
            let mut worker = self.worker(args);
            let frame = worker.next();
            worker.close();
            let (status, frames, errors) = worker.wait();
            assert_eq!(status.success(), frame.0 == CAPABILITIES);
            assert!(frames.is_empty());
            (frame, errors)
        }

        fn list(&self) -> (bool, String) {
            let output = Command::new(env!("CARGO_BIN_EXE_galben-miner"))
                .arg("--list-devices")
                .env_clear()
                .env("LD_LIBRARY_PATH", &self.0)
                .output()
                .unwrap();
            assert!(output.stdout.is_empty());
            let errors = String::from_utf8(output.stderr).unwrap();
            (output.status.success(), errors)
        }
    }

    impl Drop for Driver {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn capability(backend: u8) -> Frame {
        (CAPABILITIES, 0, vec![backend])
    }

    fn unavailable() -> Frame {
        (ERROR, 0, vec![2])
    }

    #[test]
    fn healthy_search() {
        let driver = Driver::new("healthy", &[]);
        let mut worker = driver.worker(&["--backend", "gpu"]);
        assert_eq!(worker.next(), capability(2));
        worker.send(NEW_JOB, 1, &challenge(0));
        let first = worker.stats(1);
        assert!(worker.stats(1) > first);
        worker.send(CANCEL_JOB, 1, &[]);
        worker.send(NEW_JOB, 2, &challenge(255));
        assert_eq!(worker.result(2), (SOLUTION, 2, vec![0; 16]));
        worker.send(SHUTDOWN, 0, &[]);
        let (status, _, errors) = worker.wait();
        assert!(status.success());
        assert_eq!(errors, "");
    }

    // The third batch completes and the fourth never returns.
    fn blocked_search(label: &str, end: impl FnOnce(&mut Worker)) {
        let driver = Driver::new(label, &["HANG_BATCH=4"]);
        let mut worker = driver.worker(&["--backend", "gpu"]);
        assert_eq!(worker.next(), capability(2));
        worker.send(NEW_JOB, 1, &challenge(0));
        assert_eq!(worker.stats(1), 4096);
        // No more progress: the daemon deadline must be able to expire.
        assert_eq!(
            worker.frames.recv_timeout(Duration::from_millis(1500)),
            Err(RecvTimeoutError::Timeout)
        );
        end(&mut worker);
        let (status, frames, _) = worker.wait();
        assert!(!status.success());
        assert!(frames.is_empty());
    }

    #[test]
    fn blocked_search_ends_with_input() {
        blocked_search("eof", |worker| worker.close());
    }

    #[test]
    fn blocked_search_ends_after_cancellation() {
        blocked_search("cancel", |worker| {
            worker.send(CANCEL_JOB, 1, &[]);
            worker.close();
        });
    }

    #[test]
    fn blocked_search_ends_with_shutdown() {
        blocked_search("shutdown", |worker| worker.send(SHUTDOWN, 0, &[]));
    }

    #[test]
    fn search_failures() {
        for (label, fault, target, message) in [
            ("batch", "FAIL_BATCH=4", 0, "OpenCL dispatch failed (-5)"),
            ("proof", "FALSE_POSITIVE=3", 0, "failed CPU verification"),
            ("result", "FALSE_NEGATIVE=3", 255, "result mismatch"),
        ] {
            let driver = Driver::new(label, &[fault]);
            let mut worker = driver.worker(&["--backend", "gpu"]);
            assert_eq!(worker.next(), capability(2));
            worker.send(NEW_JOB, 1, &challenge(target));
            assert_eq!(worker.result(1), (ERROR, 0, vec![3]));
            let (status, _, errors) = worker.wait();
            assert!(!status.success());
            assert!(errors.contains(message), "{errors}");
        }
    }

    #[test]
    fn next_device_is_tried() {
        let driver = Driver::new("second", &["USABLE=gpu1"]);
        for args in [&[][..], &["--backend", "gpu"], &["--device", "1"]] {
            assert_eq!(driver.select(args).0, capability(2));
        }
        let (frame, errors) = driver.select(&["--device", "0"]);
        assert_eq!(frame, unavailable());
        assert!(errors.contains("GPU 0: OpenCL context failed (-2)"));
    }

    #[test]
    fn startup_diagnostics() {
        let driver = Driver::new("build", &["BUILD_STATUS=-11"]);
        for (args, expected) in [
            (&[][..], capability(1)),
            (&["--backend", "gpu"], unavailable()),
        ] {
            let (frame, errors) = driver.select(args);
            assert_eq!(frame, expected);
            // Control characters are replaced and the long log is cut.
            for message in [
                "GPU 0: OpenCL kernel compilation failed (-11): unsupported  kernel xxx",
                "GPU 1: OpenCL context failed (-2)",
            ] {
                assert!(errors.contains(message), "{errors}");
            }
            assert!(errors.len() < 4500);
        }
        // Without a log, the original error remains.
        let driver = Driver::new("log", &["BUILD_STATUS=-11", "LOG_STATUS=-5"]);
        let (frame, errors) = driver.select(&["--device", "0"]);
        assert_eq!(frame, unavailable());
        assert!(errors.ends_with("GPU 0: OpenCL kernel compilation failed (-11)\n"));
    }

    #[test]
    fn enumeration_status() {
        // A platform without GPUs is normal, with either status.
        for (label, fault) in [("none", "EXTRA_PLATFORM=-1"), ("zero", "EXTRA_PLATFORM=0")] {
            let driver = Driver::new(label, &[fault]);
            let (frame, errors) = driver.select(&["--device", "0"]);
            assert_eq!((frame, errors.as_str()), (capability(2), ""));
            let list = "0: Simulated GPU\n1: Simulated GPU\n";
            assert_eq!(driver.list(), (true, list.into()));
        }

        // A failed platform is reported. The others remain usable, but not
        // by index.
        let failure = "platform 0: OpenCL devices failed (-6)";
        let driver = Driver::new("failed", &["EXTRA_PLATFORM=-6"]);
        for (args, expected) in [
            (&[][..], capability(2)),
            (&["--backend", "gpu"], capability(2)),
            (&["--device", "0"], unavailable()),
        ] {
            let (frame, errors) = driver.select(args);
            assert_eq!(frame, expected);
            assert!(errors.contains(failure), "{errors}");
        }
        let (complete, errors) = driver.list();
        assert!(!complete && errors.contains(failure) && errors.contains("1: Simulated GPU"));

        for (label, fault) in [
            ("count", "COUNT_STATUS=-6"),
            ("handles", "HANDLES_STATUS=-6"),
        ] {
            let driver = Driver::new(label, &[fault]);
            for (args, expected) in [
                (&[][..], capability(1)),
                (&["--backend", "gpu"], unavailable()),
            ] {
                let (frame, errors) = driver.select(args);
                assert_eq!(frame, expected);
                assert!(errors.contains(failure), "{errors}");
            }
            assert!(!driver.list().0);
        }
    }
}
