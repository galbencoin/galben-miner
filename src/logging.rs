// Diagnostics on stderr, because stdout only carries the binary protocol.
// They contain nothing from a challenge except its height and difficulty.
use std::fmt;
use std::io::{self, Write};
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::{Duration, Instant};

// Time between two progress messages.
const PROGRESS: Duration = Duration::from_secs(10);

// Levels from the least detailed one to the most detailed one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    Error,
    Warn,
    Info,
    Debug,
}

impl Level {
    // Converts the name of a level. The names are the same as in galbend.
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "error" => Some(Self::Error),
            "warn" => Some(Self::Warn),
            "info" => Some(Self::Info),
            "debug" => Some(Self::Debug),
            _ => None,
        }
    }
}

// Most detailed level that is written.
static LEVEL: AtomicU8 = AtomicU8::new(Level::Warn as u8);

// Selects the level of the process.
pub fn set_level(level: Level) {
    LEVEL.store(level as u8, Ordering::Relaxed);
}

// Reports whether the messages of a level are written.
pub fn enabled(level: Level) -> bool {
    level as u8 <= LEVEL.load(Ordering::Relaxed)
}

// Writes one line. A closed stderr must not stop the worker.
pub fn write(message: fmt::Arguments) {
    let _ = writeln!(io::stderr(), "[miner] {message}");
}

// Formats and writes a message if its level is enabled.
macro_rules! log {
    ($level:ident, $($arg:tt)*) => {
        if $crate::logging::enabled($crate::logging::Level::$level) {
            $crate::logging::write(format_args!($($arg)*));
        }
    };
}
pub(crate) use log;

// Measures the searches of a session. The daemon replaces the jobs often, so
// a progress message covers every job since the previous message.
pub struct Meter {
    // Average attempts to solve the current job.
    expected: f64,
    // Attempts already counted for the current job.
    counted: u64,
    // Attempts since the last solution, divided by the average.
    effort: f64,
    hashes: u64,
    since: Instant,
}

impl Meter {
    pub fn new() -> Self {
        Self {
            expected: f64::INFINITY,
            counted: 0,
            effort: 0.0,
            hashes: 0,
            since: Instant::now(),
        }
    }

    // Prepares the counters for a new job. MINER-PROTOCOL.md describes the
    // fields of the challenge.
    pub fn begin(&mut self, id: u64, challenge: &[u8]) {
        let height = u64::from_be_bytes(challenge[1..9].try_into().unwrap());
        let target = challenge[2861..]
            .iter()
            .fold(0.0, |n, byte| n * 256.0 + f64::from(*byte));
        self.expected = 2f64.powi(512) / target;
        self.counted = 0;
        log!(
            Debug,
            "Search started job_id={id} height={height} expected_hashes={:.3e}",
            self.expected
        );
    }

    // Adds the cumulative attempts of the current job.
    fn add(&mut self, hashes: u64) {
        let new = hashes - self.counted;
        self.counted = hashes;
        self.hashes += new;
        self.effort += new as f64 / self.expected;
    }

    // Reports the progress if the interval has passed. The search has no
    // memory, so the effort can exceed 100 percent.
    pub fn progress(&mut self, id: u64, hashes: u64) {
        self.add(hashes);
        let elapsed = self.since.elapsed();
        if elapsed < PROGRESS {
            return;
        }
        log!(
            Info,
            "Search progress job_id={id} hashes={} hashes_per_second={:.0} effort_percent={:.2}",
            self.hashes,
            self.hashes as f64 / elapsed.as_secs_f64(),
            self.effort * 100.0
        );
        self.hashes = 0;
        self.since = Instant::now();
    }

    // Reports a solution and starts to measure the next one.
    pub fn solved(&mut self, id: u64, hashes: u64) {
        self.add(hashes);
        log!(
            Info,
            "Solution found job_id={id} hashes={hashes} effort_percent={:.2}",
            self.effort * 100.0
        );
        self.effort = 0.0;
    }

    // Reports a job that ended without a solution.
    pub fn cancelled(&mut self, id: u64, hashes: u64) {
        self.add(hashes);
        log!(Debug, "Search cancelled job_id={id} hashes={hashes}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effort_and_levels() {
        // One of every 256 attempts qualifies with this target.
        let mut challenge = [0; crate::pow::CHALLENGE_SIZE];
        challenge[2861] = 1;
        let mut meter = Meter::new();
        meter.begin(1, &challenge);
        meter.progress(1, 64);
        meter.progress(1, 128);
        assert_eq!((meter.hashes, meter.effort), (128, 0.5));
        meter.cancelled(1, 192);
        // The effort continues in the next job until there is a solution.
        meter.begin(2, &challenge);
        meter.progress(2, 128);
        assert_eq!((meter.hashes, meter.effort), (320, 1.25));
        meter.solved(2, 256);
        assert_eq!((meter.hashes, meter.effort), (448, 0.0));
        // No nonce qualifies with a zero target.
        challenge[2861] = 0;
        meter.begin(3, &challenge);
        meter.progress(3, 1000);
        assert_eq!(meter.effort, 0.0);
        assert!(Level::parse("trace").is_none());
        assert_eq!(Level::parse("debug"), Some(Level::Debug));
    }
}
