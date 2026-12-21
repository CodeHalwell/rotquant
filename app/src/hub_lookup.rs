//! One cancellable request to the metadata-only recipe planner.
use eframe::egui;
use serde_json::Value;
use std::{
    io::{self, Read, Write},
    path::Path,
    process::{Child, Command, ExitStatus, Stdio},
    sync::mpsc::{self, Receiver, RecvTimeoutError, Sender},
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

const TIMEOUT: Duration = Duration::from_secs(60);
const OUTPUT_LIMIT: usize = 1 << 20;
const ERROR_LIMIT: usize = 64 << 10;
const FAILED: &str = "The recipe planner stopped. Check the local RotQuant environment.";
const INPUT: &str = "Paste one Hugging Face model URL or repository ID.";
type Plan = Result<Value, String>;

enum Event {
    Cancel,
    Output(Vec<u8>),
    Errors(Vec<u8>),
    Failed(&'static str),
}

struct Job {
    sender: Sender<Event>,
    worker: JoinHandle<Plan>,
}

#[derive(Default)]
pub struct Lookup {
    job: Option<Job>,
}

fn command() -> Command {
    let mut cmd = Command::new("uv");
    cmd.args([
        "run",
        "--offline",
        "--no-sync",
        "python",
        "-m",
        "scripts.plan_recipe",
        "--url-stdin",
    ])
    // Only the purpose-built public metadata client may access the Hub.
    .env("HF_HUB_OFFLINE", "1")
    .env("TRANSFORMERS_OFFLINE", "1")
    .env("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    .env("CUDA_VISIBLE_DEVICES", "")
    .env("PYTHONDONTWRITEBYTECODE", "1");
    cmd
}

impl Lookup {
    pub fn active(&self) -> bool {
        self.job.is_some()
    }

    pub fn start(&mut self, root: &Path, source: &str) -> Result<(), String> {
        self.launch(command(), root, source, TIMEOUT)
    }

    fn launch(
        &mut self,
        mut cmd: Command,
        root: &Path,
        source: &str,
        timeout: Duration,
    ) -> Result<(), String> {
        if self.active() {
            return Err("A model lookup is already running.".into());
        }
        let source = source.trim();
        if source.is_empty() || source.len() > 4096 || source.chars().any(char::is_control) {
            return Err(INPUT.into());
        }
        let source = source.to_owned();
        cmd.current_dir(root)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0);
        }
        let (sender, events) = mpsc::channel();
        let tx = sender.clone();
        let worker = thread::Builder::new()
            .name("hub-lookup".into())
            .spawn(move || run(cmd, source, tx, events, timeout))
            .map_err(|_| "Could not start the model lookup.")?;
        self.job = Some(Job { sender, worker });
        Ok(())
    }

    pub fn poll(&mut self, ctx: &egui::Context) -> Option<Plan> {
        if !self.job.as_ref()?.worker.is_finished() {
            ctx.request_repaint_after(Duration::from_millis(100));
            return None;
        }
        Some(
            self.job
                .take()?
                .worker
                .join()
                .unwrap_or_else(|_| Err(FAILED.into())),
        )
    }

    pub fn cancel(&mut self) {
        if let Some(job) = self.job.take() {
            let _ = job.sender.send(Event::Cancel);
            // The controller never waits on pipe I/O. Join it before allowing a
            // replacement lookup or leaving Studio with a live uv process.
            let _ = job.worker.join();
        }
    }
}

impl Drop for Lookup {
    fn drop(&mut self) {
        self.cancel();
    }
}

struct Group {
    child: Child,
    status: Option<ExitStatus>,
}

impl Group {
    fn signal(&mut self) {
        #[cfg(unix)]
        {
            let pid = self.child.id() as libc::pid_t;
            // SAFETY: process_group(0) made this child's private group. The
            // leader has not been reaped, so its PID cannot have been reused.
            if pid > 1 && unsafe { libc::killpg(pid, libc::SIGKILL) } == 0 {
                return;
            }
        }
        let _ = self.child.kill();
    }

    fn check(&mut self) -> io::Result<Option<ExitStatus>> {
        if self.status.is_none() {
            #[cfg(any(target_os = "macos", target_os = "linux"))]
            {
                // A crashed launcher may leave children holding its pipes.
                // SAFETY: inspect only our own process and keep it unreaped.
                let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
                let flags = libc::WEXITED | libc::WNOHANG | libc::WNOWAIT;
                if unsafe { libc::waitid(libc::P_PID, self.child.id() as _, &mut info, flags) } != 0
                {
                    return Err(io::Error::last_os_error());
                }
                if unsafe { info.si_pid() } == 0 {
                    return Ok(None);
                }
                self.signal();
            }
            self.status = self.child.try_wait()?;
        }
        Ok(self.status)
    }
}

impl Drop for Group {
    fn drop(&mut self) {
        if self.status.is_none() {
            self.signal();
            let _ = self.child.wait();
        }
    }
}

fn read_pipe(pipe: impl Read, limit: usize, success: fn(Vec<u8>) -> Event) -> Event {
    let mut bytes = Vec::new();
    match pipe.take((limit + 1) as u64).read_to_end(&mut bytes) {
        Ok(n) if n <= limit => success(bytes),
        Ok(_) => Event::Failed("The planner exceeded its response size limit."),
        Err(_) => Event::Failed(FAILED),
    }
}

fn run(
    mut cmd: Command,
    source: String,
    tx: Sender<Event>,
    events: Receiver<Event>,
    timeout: Duration,
) -> Plan {
    let deadline = Instant::now() + timeout;
    let child = cmd.spawn().map_err(|e| match e.kind() {
        io::ErrorKind::NotFound => {
            "Cannot find uv or the RotQuant checkout. Check your installation."
        }
        _ => "Could not start uv to inspect this model.",
    })?;
    let mut group = Group {
        child,
        status: None,
    };
    let mut stdin = group.child.stdin.take().ok_or(FAILED)?;
    let stdout = group.child.stdout.take().ok_or(FAILED)?;
    let stderr = group.child.stderr.take().ok_or(FAILED)?;

    // Each pipe produces at most one bounded event. Keep backpressure off
    // the controller so a stalled child cannot prevent cancellation.
    let writer = tx.clone();
    thread::spawn(move || {
        if writeln!(stdin, "{source}").is_err() {
            let _ = writer.send(Event::Failed(FAILED));
        }
    });
    let reader = tx.clone();
    thread::spawn(move || {
        let _ = reader.send(read_pipe(stdout, OUTPUT_LIMIT, Event::Output));
    });
    thread::spawn(move || {
        let _ = tx.send(read_pipe(stderr, ERROR_LIMIT, Event::Errors));
    });
    let (mut output, mut errors): (Option<Vec<u8>>, Option<Vec<u8>>) = (None, None);
    loop {
        if let (Some(status), Some(out), Some(err)) =
            (group.check().map_err(|_| FAILED)?, &output, &errors)
        {
            if !status.success() {
                return Err(message(err).into());
            }
            return serde_json::from_slice::<Value>(out)
                .ok()
                .filter(Value::is_object)
                .ok_or_else(|| "The recipe planner returned an invalid plan.".into());
        }
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err("Model lookup timed out. Check your connection and try again.".into());
        }
        match events.recv_timeout(left.min(Duration::from_millis(40))) {
            Ok(Event::Output(data)) => output = Some(data),
            Ok(Event::Errors(data)) => errors = Some(data),
            Ok(Event::Failed(reason)) => return Err(reason.into()),
            Ok(Event::Cancel) | Err(RecvTimeoutError::Disconnected) => {
                return Err("Lookup cancelled.".into());
            }
            Err(RecvTimeoutError::Timeout) => (),
        }
    }
}

// Never echo the pasted URL, access tokens, exceptions or server text.
fn message(stderr: &[u8]) -> &'static str {
    let text = String::from_utf8_lossy(stderr);
    let line = text.trim_end().lines().next_back().unwrap_or_default();
    let reason = line.split_once("error: ").map_or(line, |(_, rest)| rest);
    if reason.starts_with("Invalid Hugging Face model") {
        INPUT
    } else if reason.starts_with("Invalid Hugging Face revision") {
        "Check the revision in the model link or paste the repository URL."
    } else if reason.starts_with("Hugging Face model is private") {
        "This model requires access. Paste a publicly readable model instead."
    } else if reason.starts_with("Hugging Face model or revision not found") {
        "Hugging Face could not find this model or revision. Check the link."
    } else if reason.starts_with("Hugging Face rate limit") {
        "Hugging Face is limiting requests. Try again later."
    } else if reason.starts_with("Unable to connect to Hugging Face") {
        "Cannot reach Hugging Face. Check your connection and try again."
    } else if reason.starts_with("Hugging Face metadata")
        || reason.starts_with("Unexpected Hugging Face")
        || reason.starts_with("Hugging Face refused")
    {
        "Could not verify the Hugging Face metadata. Check the model link."
    } else {
        FAILED
    }
}

#[cfg(all(unix, test))]
mod tests {
    use super::*;
    use std::fs;

    fn python(code: &str) -> Command {
        let mut cmd = Command::new("python3");
        cmd.args(["-I", "-B", "-S", "-c", code]);
        cmd
    }

    fn finish(lookup: &mut Lookup) -> Plan {
        let ctx = egui::Context::default();
        let limit = Instant::now() + Duration::from_secs(5);
        loop {
            if let Some(plan) = lookup.poll(&ctx) {
                assert!(!lookup.active());
                assert!(lookup.poll(&ctx).is_none());
                return plan;
            }
            assert!(Instant::now() < limit);
            thread::sleep(Duration::from_millis(5));
        }
    }

    fn stub(code: &str) -> Plan {
        let mut lookup = Lookup::default();
        lookup
            .launch(
                python(code),
                Path::new("."),
                "https://huggingface.co/test/model?token=secret",
                TIMEOUT,
            )
            .unwrap();
        assert!(lookup.active());
        assert!(lookup.start(Path::new("."), "other/model").is_err());
        finish(&mut lookup)
    }

    #[test]
    fn single_line_on_stdin_and_no_hidden_hub_or_gpu_use() {
        let cmd = command();
        assert_eq!(cmd.get_program(), "uv");
        assert_eq!(
            cmd.get_args().collect::<Vec<_>>(),
            [
                "run",
                "--offline",
                "--no-sync",
                "python",
                "-m",
                "scripts.plan_recipe",
                "--url-stdin"
            ]
        );
        for (key, value) in [
            ("HF_HUB_OFFLINE", "1"),
            ("TRANSFORMERS_OFFLINE", "1"),
            ("CUDA_VISIBLE_DEVICES", ""),
        ] {
            assert!(
                cmd.get_envs()
                    .any(|(k, v)| k == key && v == Some(value.as_ref()))
            );
        }
        let mut lookup = Lookup::default();
        for bad in ["", "url\nurl", &"x".repeat(4097)] {
            assert!(lookup.start(Path::new("."), bad).is_err());
            assert!(!lookup.active());
        }
        let plan = stub(
            r#"import sys, json
assert sys.argv == ['-c']
assert sys.stdin.read() == "https://huggingface.co/test/model?token=secret\n"
print("warning", file=sys.stderr)
print(json.dumps({"stage":"metadata"}))"#,
        )
        .unwrap();
        assert_eq!(plan["stage"], "metadata");
    }

    #[test]
    fn failed_requests_never_replay_raw_input_or_accept_partial_results() {
        let err = stub(
            r#"import sys
print("plan_recipe.py: error: Hugging Face rate limit reached.", sys.stdin.read(), file=sys.stderr)
print("{}")
sys.exit(2)"#,
        )
        .unwrap_err();
        assert!(err.contains("limiting"));
        assert!(!err.contains("secret") && !err.contains("https"));
        assert_eq!(
            stub("import sys; sys.exit(sys.stdin.read())").unwrap_err(),
            FAILED
        );
        for code in ["print('[]')", "print('{}{}')", "print('invalid')"] {
            assert!(stub(code).is_err());
        }
        let mut lookup = Lookup::default();
        lookup
            .launch(
                Command::new("/absent-rotquant-test/uv"),
                Path::new("."),
                "owner/id",
                TIMEOUT,
            )
            .unwrap();
        assert!(finish(&mut lookup).unwrap_err().contains("uv"));
    }

    #[test]
    fn oversized_pipe_aborts_before_a_stalled_process_exits() {
        for name in ["stdout", "stderr"] {
            let code = format!(
                "import time,sys; print('a'*2000000, file=sys.{name}, flush=True); time.sleep(10)"
            );
            assert!(stub(&code).unwrap_err().contains("size limit"));
        }
    }

    #[test]
    fn timeout_does_not_require_ui_polling() {
        let mut lookup = Lookup::default();
        lookup
            .launch(
                python("import time; time.sleep(10)"),
                Path::new("."),
                "owner/id",
                Duration::from_millis(100),
            )
            .unwrap();
        let limit = Instant::now() + Duration::from_secs(5);
        while !lookup.job.as_ref().unwrap().worker.is_finished() {
            assert!(Instant::now() < limit);
            thread::sleep(Duration::from_millis(10));
        }
        assert!(finish(&mut lookup).unwrap_err().contains("timed out"));
    }

    #[test]
    fn cancellation_reaps_the_process_group_and_discards_the_result() {
        let dir = std::env::temp_dir().join(format!("rq-hub-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let mut lookup = Lookup::default();
        let cmd = python(
            r#"import os, time
if os.fork() == 0:
    with open("child", "w") as f:
        f.write(str(os.getpid()))
time.sleep(10)"#,
        );
        lookup.launch(cmd, &dir, "owner/id", TIMEOUT).unwrap();
        let limit = Instant::now() + Duration::from_secs(5);
        let pid = loop {
            assert!(Instant::now() < limit);
            if let Some(pid) = fs::read_to_string(dir.join("child"))
                .ok()
                .and_then(|s| s.parse::<i32>().ok())
            {
                break pid;
            }
            thread::sleep(Duration::from_millis(10));
        };
        lookup.cancel();
        assert!(!lookup.active());
        assert!(lookup.poll(&egui::Context::default()).is_none());
        // SAFETY: signal 0 checks existence without signalling any process.
        while unsafe { libc::kill(pid, 0) } == 0 {
            assert!(Instant::now() < limit);
            thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(io::Error::last_os_error().raw_os_error(), Some(libc::ESRCH));
        fs::remove_dir_all(dir).unwrap();
    }
}
