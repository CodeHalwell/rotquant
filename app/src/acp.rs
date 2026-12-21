//! Single-turn Agent Client Protocol v1 over newline-delimited JSON-RPC.
//! Only permission decisions are delegated to the user. The client provides
//! no filesystem, terminal or authentication services to the child.
use serde_json::{Value, json};
#[path = "acp_permission.rs"]
mod permission;
use std::{
    collections::HashMap,
    io::{BufRead, BufReader, Read, Write},
    path::Path,
    process::{Child, Command, Stdio},
    sync::mpsc::{self, Receiver, Sender, SyncSender},
    thread,
    time::{Duration, Instant},
};

const SETUP: Duration = Duration::from_secs(45);
const IDLE: Duration = Duration::from_secs(600);
const CANCEL: Duration = Duration::from_millis(1500);
const MAX_FRAME: usize = 4 << 20;

#[derive(Debug)]
pub enum Event {
    Log(String),
    Text(String),
    Permission {
        title: String,
        details: String,
        options: Vec<(String, String)>,
    },
    Finished(bool, String),
}

enum Action {
    Cancel,
    Decide(Option<String>),
}

pub struct Client {
    control: Sender<Action>,
    events: Receiver<Event>,
    finished: bool,
}

impl Client {
    pub fn poll(&mut self) -> Vec<Event> {
        let mut events = Vec::new();
        while !self.finished && events.len() < 256 {
            let event = match self.events.try_recv() {
                Ok(event) => event,
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    Event::Finished(false, "Agent disconnected".into())
                }
            };
            self.finished = matches!(event, Event::Finished(..));
            events.push(event);
        }
        events
    }

    pub fn cancel(&mut self) {
        let _ = self.control.send(Action::Cancel);
    }

    pub fn decide(&mut self, option: Option<String>) {
        let _ = self.control.send(Action::Decide(option));
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        self.cancel();
    }
}

// Keep the leader unreaped until the last group signal. An adapter can spawn
// MCP servers that inherit pipes and outlive a crashed parent.
struct Agent(Child);

impl Agent {
    fn exited(&self) -> bool {
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        {
            // SAFETY: inspect only our child, without reaping the process-group
            // leader. Descendants may still hold the adapter's stdout open.
            unsafe {
                let mut info: libc::siginfo_t = std::mem::zeroed();
                let flags = libc::WEXITED | libc::WNOHANG | libc::WNOWAIT;
                libc::waitid(libc::P_PID, self.0.id() as _, &mut info, flags) == 0
                    && info.si_pid() != 0
            }
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        {
            false
        }
    }
}

impl Drop for Agent {
    fn drop(&mut self) {
        #[cfg(unix)]
        {
            let pid = self.0.id() as libc::pid_t;
            if pid > 1 {
                // SAFETY: process_group(0) created this private group at spawn.
                unsafe { libc::killpg(pid, libc::SIGTERM) };
                thread::sleep(Duration::from_millis(80));
                unsafe { libc::killpg(pid, libc::SIGKILL) };
            }
        }
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

type Outcome<T> = Result<T, &'static str>;

/// Isolate both pipes from the controller so an agent that stops reading
/// stdin cannot block cancellation. Backpressure bounds queued wire traffic.
fn transport(child: &mut Child) -> (SyncSender<Value>, Receiver<Outcome<Value>>) {
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());
    let (tx, rx) = mpsc::sync_channel::<Value>(16);
    let (input, messages) = mpsc::sync_channel(8);
    let failure = input.clone();
    thread::spawn(move || {
        for value in rx {
            if writeln!(stdin, "{value}")
                .and_then(|_| stdin.flush())
                .is_err()
            {
                let _ = failure.send(Err("Agent closed its input"));
                return;
            }
        }
    });
    thread::spawn(move || {
        loop {
            let mut line = Vec::new();
            let msg = match stdout
                .by_ref()
                .take((MAX_FRAME + 1) as u64)
                .read_until(b'\n', &mut line)
            {
                Ok(0) | Err(_) => Err("Agent exited before finishing the turn"),
                Ok(n) if n > MAX_FRAME => Err("Agent message exceeded the size limit"),
                Ok(_) => serde_json::from_slice(&line).map_err(|_| "Invalid agent JSON"),
            };
            let failed = msg.is_err();
            if input.send(msg).is_err() || failed {
                return;
            }
        }
    });
    (tx, messages)
}

fn sensitive(s: &str) -> bool {
    let s = s.to_ascii_lowercase();
    [
        "bearer ",
        "authorization:",
        "password",
        "token=",
        "token:",
        "--token",
        "--secret",
        "authorization=",
        "client_secret",
        "access_token",
        "refresh_token",
        "api_key",
        "api-key",
        "apikey",
        "secret=",
        "private key",
        "-----begin ",
        "aws_secret",
        "hf_",
        "sk-",
        "ghp_",
        "github_pat_",
        "ya29.",
        "x-goog-signature",
        "x-amz-signature",
        "xoxb-",
        "xoxp-",
        "cookie:",
    ]
    .iter()
    .any(|k| s.contains(k))
        || (s.contains("://") && s.contains('@'))
}

fn safe(s: &str) -> String {
    if sensitive(s)
        || s.len() > 2048
        || s.chars()
            .any(|c| c.is_control() && !matches!(c, '\n' | '\t'))
    {
        "[redacted]".into()
    } else {
        s.to_owned()
    }
}

#[derive(Clone, Default)]
struct Tool {
    title: String,
    codex_call: Option<permission::Card>,
}

impl Tool {
    fn update(&mut self, value: &Value, scope: &[String]) {
        if let Some(title) = value["title"].as_str() {
            self.title = safe(title);
        }
        // Keep only a validated summary for a subsequent ID-only Codex
        // permission. Never reuse it after the tool or its arguments change.
        if value["sessionUpdate"] == "tool_call"
            || [
                "rawInput",
                "title",
                "kind",
                "content",
                "locations",
                "rawOutput",
            ]
            .iter()
            .any(|k| value.get(*k).is_some())
        {
            self.codex_call =
                if value["_meta"]["is_mcp_tool_call"] == true && value["kind"] == "execute" {
                    permission::direct(value, scope)
                } else {
                    None
                };
        }
    }
}

struct Pending {
    id: Value,
    once: String,
}

struct Turn {
    wire: SyncSender<Value>,
    events: Sender<Event>,
    session: String,
    pending: Option<Pending>,
    tiers: Vec<String>,
    tools: HashMap<String, Tool>,
    text: String,
    hidden_line: bool,
    private_block: bool,
    remaining: usize,
}

impl Turn {
    fn send(&self, value: Value) -> Outcome<()> {
        self.wire
            .try_send(value)
            .map_err(|_| "Agent stopped accepting requests")
    }

    fn emit(&mut self, event: Event) -> Outcome<()> {
        let bytes = match &event {
            Event::Text(text) | Event::Log(text) => text.len(),
            _ => 8192,
        };
        self.remaining = self
            .remaining
            .checked_sub(bytes + 64)
            .ok_or("Agent output limit reached")?;
        self.events.send(event).map_err(|_| "Cancelled")
    }

    fn request(&self, id: u64, method: &str, params: Value) -> Outcome<()> {
        self.send(json!({"jsonrpc":"2.0","id":id,"method":method,"params":params}))
    }

    fn reply(&self, id: &Value, choice: Option<String>) -> Outcome<()> {
        let outcome = match choice {
            Some(selected) => json!({"outcome":"selected","optionId":selected}),
            None => json!({"outcome":"cancelled"}),
        };
        self.send(json!({"jsonrpc":"2.0","id":id,"result":{"outcome":outcome}}))
    }

    fn decide(&mut self, choice: Option<String>) -> Outcome<()> {
        if let Some(pending) = self.pending.take() {
            self.reply(&pending.id, choice.filter(|id| *id == pending.once))?;
        }
        Ok(())
    }

    fn permission(&mut self, id: &Value, params: &Value) -> Outcome<()> {
        let call = &params["toolCall"];
        let Some(key) = call["toolCallId"]
            .as_str()
            .filter(|s| !s.is_empty() && s.len() <= 256)
        else {
            return self.reply(id, None);
        };
        let prior = self.tools.get(key).and_then(|t| t.codex_call.as_ref());
        let Some((card, once)) = permission::request(params, prior, &self.tiers) else {
            self.emit(Event::Log("Blocked an unsupported agent request".into()))?;
            return self.reply(id, None);
        };
        self.pending = Some(Pending {
            id: id.clone(),
            once: once.clone(),
        });
        self.emit(Event::Permission {
            title: card.title.into(),
            details: card.details,
            options: vec![(once, "Allow once".into())],
        })
    }

    fn stream(&mut self, chunk: &str, flush: bool) -> Outcome<()> {
        self.text.push_str(chunk);
        if self.text.len() > MAX_FRAME {
            return Err("Agent message too long");
        }
        // Split tokens (including split credentials) are held until a boundary.
        let end = if flush {
            self.text.len()
        } else {
            let Some((i, c)) = chunk.char_indices().rfind(|(_, c)| c.is_whitespace()) else {
                return Ok(());
            };
            self.text.len() - chunk.len() + i + c.len_utf8()
        };
        let mut clean = String::new();
        for part in self.text[..end].split_inclusive('\n') {
            if !self.hidden_line && !self.private_block {
                if sensitive(part) {
                    self.hidden_line = true;
                    clean.push_str("[redacted]\n");
                } else {
                    clean.extend(
                        part.chars()
                            .filter(|c| !c.is_control() || matches!(c, '\n' | '\t')),
                    );
                }
            }
            if part.contains("-----BEGIN ") {
                self.private_block = true;
            }
            if part.contains("-----END ") {
                self.private_block = false;
                self.hidden_line = true;
            }
            if part.ends_with('\n') {
                self.hidden_line = false;
            }
        }
        self.text.drain(..end);
        if !clean.is_empty() {
            self.emit(Event::Text(clean))?;
        }
        Ok(())
    }

    fn update(&mut self, update: &Value) -> Outcome<()> {
        match update["sessionUpdate"].as_str() {
            Some("agent_message_chunk") if update["content"]["type"] == "text" => {
                if let Some(text) = update["content"]["text"].as_str() {
                    self.stream(text, false)?;
                }
            }
            Some("tool_call" | "tool_call_update") => {
                let Some(key) = update["toolCallId"].as_str().filter(|k| k.len() <= 256) else {
                    return Ok(());
                };
                if self.tools.len() >= 256 && !self.tools.contains_key(key) {
                    return Err("Too many simultaneous tool calls");
                }
                let tool = self.tools.entry(key.to_owned()).or_default();
                tool.update(update, &self.tiers);
                let status = match update["status"].as_str() {
                    Some("in_progress") => "Running",
                    Some("completed") => "Completed",
                    Some("failed") => "Failed",
                    _ => "Requested",
                };
                let label = if tool.title.is_empty() {
                    "Agent tool"
                } else {
                    &tool.title
                };
                let log = format!("{status} · {label}");
                if matches!(update["status"].as_str(), Some("completed" | "failed")) {
                    self.tools.remove(key);
                }
                self.emit(Event::Log(log))?;
            }
            Some("plan") => {
                if let Some(entries) = update["entries"].as_array() {
                    let complete = entries
                        .iter()
                        .filter(|e| e["status"] == "completed")
                        .count();
                    self.emit(Event::Log(format!(
                        "Plan · {complete} of {} complete",
                        entries.len()
                    )))?;
                }
            }
            _ => {} // Thoughts, user echoes, unsupported content and metadata stay private.
        }
        Ok(())
    }

    fn run(
        &mut self,
        agent: &Agent,
        incoming: Receiver<Outcome<Value>>,
        control: Receiver<Action>,
        cwd: &str,
        servers: Vec<Value>,
        prompt: String,
    ) -> Outcome<()> {
        let mut stage = 1;
        let mut deadline = Instant::now() + SETUP;
        let mut cancelling = false;
        self.request(1, "initialize", json!({
            "protocolVersion":1, "clientCapabilities":{},
            "clientInfo":{"name":"rotquant","title":"RotQuant","version":env!("CARGO_PKG_VERSION")}
        }))?;
        loop {
            if !cancelling {
                match control.try_recv() {
                    Ok(Action::Decide(choice)) => self.decide(choice)?,
                    Ok(Action::Cancel) | Err(mpsc::TryRecvError::Disconnected) => {
                        if stage != 3 {
                            return Err("Cancelled");
                        }
                        cancelling = true;
                        deadline = Instant::now() + CANCEL;
                        self.decide(None)?;
                        self.send(json!({"jsonrpc":"2.0","method":"session/cancel","params":{"sessionId":self.session}}))?;
                    }
                    Err(mpsc::TryRecvError::Empty) => {}
                }
            }
            if Instant::now() >= deadline {
                return Err(if cancelling {
                    "Cancelled"
                } else {
                    "Agent response timed out"
                });
            }
            let msg = match incoming.recv_timeout(Duration::from_millis(30)) {
                Ok(frame) => frame?,
                Err(mpsc::RecvTimeoutError::Timeout) if agent.exited() => {
                    return Err("Agent exited early");
                }
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(_) => return Err("Agent disconnected"),
            };
            if msg["jsonrpc"] != "2.0" {
                return Err("Expected ACP JSON-RPC 2.0");
            }
            let params = &msg["params"];
            let id = &msg["id"];
            if let Some(method) = msg["method"].as_str() {
                let active = stage == 3 && params["sessionId"] == self.session;
                if !id.is_null() {
                    if method == "session/request_permission" {
                        if !active || cancelling || self.pending.is_some() {
                            self.reply(id, None)?
                        } else {
                            self.permission(id, params)?;
                        }
                    } else {
                        self.send(json!({"jsonrpc":"2.0","id":id,"error":{"code":-32601,"message":"Method not found"}}))?;
                    }
                } else if active && method == "session/update" {
                    if !cancelling {
                        deadline = Instant::now() + IDLE;
                    }
                    self.update(&params["update"])?;
                }
                continue;
            }
            if *id != stage {
                return Err("Unexpected agent response ID");
            }
            if cancelling {
                return Err("Cancelled");
            }
            if msg.get("error").is_some() {
                return Err(if msg["error"]["code"] == -32000 {
                    "Sign in with the agent's CLI first"
                } else {
                    "Agent rejected the ACP request"
                });
            }
            let result = &msg["result"];
            match stage {
                1 => {
                    if result["protocolVersion"] != 1 {
                        return Err("Agent does not support ACP v1");
                    }
                    self.emit(Event::Log("Connected · ACP v1".into()))?;
                    self.request(2, "session/new", json!({"cwd":cwd, "mcpServers":servers}))?;
                    deadline = Instant::now() + SETUP;
                }
                2 => {
                    self.session = result["sessionId"]
                        .as_str()
                        .filter(|v| !v.is_empty() && v.len() <= 4096)
                        .ok_or("Missing agent session ID")?
                        .to_owned();
                    self.emit(Event::Log("Session ready".into()))?;
                    self.request(
                        3,
                        "session/prompt",
                        json!({"sessionId":self.session,
                        "prompt":[{"type":"text","text":prompt}]}),
                    )?;
                    deadline = Instant::now() + IDLE;
                }
                _ => {
                    self.stream("", true)?;
                    return match result["stopReason"].as_str() {
                        Some("end_turn") if self.pending.is_none() => Ok(()),
                        Some("cancelled") => Err("Cancelled"),
                        Some("max_tokens" | "max_turn_requests") => {
                            Err("Agent reached its turn limit")
                        }
                        Some("refusal") => Err("Agent declined the request"),
                        _ => Err("Agent returned an incomplete turn"),
                    };
                }
            }
            stage += 1;
        }
    }
}

pub fn start(
    program: &Path,
    args: Vec<String>,
    cwd: &Path,
    mcp_servers: Vec<Value>,
    prompt: String,
    tiers: Vec<String>,
) -> Result<Client, String> {
    if prompt.trim().is_empty() || prompt.len() > MAX_FRAME || !cwd.is_absolute() || !cwd.is_dir() {
        return Err(
            "Choose an absolute project directory and a nonempty prompt up to 4 MiB.".into(),
        );
    }
    let cwd = cwd.to_str().ok_or("Invalid project directory")?.to_owned();
    let mut cmd = Command::new(program);
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    let mut agent = Agent(
        cmd.args(args)
            .current_dir(&cwd)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("Could not start the ACP adapter ({e})"))?,
    );
    let (events, rx) = mpsc::channel();
    let (control, actions) = mpsc::channel();
    thread::spawn(move || {
        let (wire, incoming) = transport(&mut agent.0);
        let mut turn = Turn {
            wire,
            events: events.clone(),
            session: String::new(),
            pending: None,
            tiers,
            tools: HashMap::new(),
            text: String::new(),
            hidden_line: false,
            private_block: false,
            remaining: 8 << 20,
        };
        let result = turn.run(&agent, incoming, actions, &cwd, mcp_servers, prompt);
        let _ = turn.decide(None);
        drop(turn); // close stdin before terminating this adapter's process group
        thread::sleep(Duration::from_millis(100));
        drop(agent);
        let _ = events.send(match result {
            Ok(()) => Event::Finished(true, "Turn complete".into()),
            Err(reason) => Event::Finished(false, reason.into()),
        });
    });
    Ok(Client {
        control,
        events: rx,
        finished: false,
    })
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    // A local JSON-RPC peer. No agent binaries, files, credentials or network calls.
    const PEER: &str = r#"
import json, os, sys, time
mode = sys.argv[1]
def receive():
    obj = json.loads(input())
    assert obj['jsonrpc'] == '2.0'
    return obj
def send(**msg):
    print(json.dumps(dict(jsonrpc='2.0', **msg)), flush=True)
def update(event, session='session', **fields):
    send(method='session/update', params=dict(sessionId=session, update=dict(sessionUpdate=event, **fields)))
def text(value):
    update('agent_message_chunk', content=dict(type='text', text=value))
init = receive()
assert init['method'] == 'initialize' and init['params']['protocolVersion'] == 1
assert not init['params']['clientCapabilities']
if mode == 'crash': sys.exit(2)
send(id=init['id'], result=dict(protocolVersion=2 if mode=='wrong' else 1, agentCapabilities={}))
session = receive()
assert session['method'] == 'session/new' and session['params']['cwd'] == os.getcwd()
assert session['params']['mcpServers'][0]['name'] == 'rotquant'
send(id=session['id'],result=dict(sessionId='session'))
turn = receive()
assert turn['method'] == 'session/prompt'
assert turn['params'] == dict(sessionId='session', prompt=[dict(type='text', text='test\nprompt')])
print('hidden stderr', file=sys.stderr)
update('agent_thought_chunk', content=dict(type='text', text='hidden reasoning'))
update('agent_message_chunk',session='another',content=dict(type='text',text='hidden session'))
text('Ready ')
text('hf_')
text('hiddencredential\n')
send(id=1,method='fs/read_text_file',params={})
assert receive()['error']['code'] == -32601
opts = [dict(optionId='always',kind='allow_always',name='Allow always'),
        dict(optionId='yes', kind='allow_once', name='hidden'),
        dict(optionId='reject',kind='reject_once',name='Deny')]
def blocked(call, options=opts, **fields):
    send(id='denied',method='session/request_permission',
         params=dict(sessionId='session',toolCall=call,options=options,**fields))
    reply = receive()
    assert reply['id']=='denied' and reply['result']['outcome']==dict(outcome='cancelled')
blocked(dict(toolCallId='cmd',title='mcp__rotquant__start_study',kind='execute',
             rawInput=dict(command='echo hidden')))
blocked(dict(toolCallId='edit',kind='edit',status='pending'))
blocked(dict(toolCallId='missing',kind='execute',status='pending'),_meta=dict(is_mcp_tool_approval=True))
if mode == 'claude':
    call = dict(toolCallId='tool',kind='other',title='mcp__rotquant__start_study',
                rawInput=dict(tiers=['RQ1']),content=[])
    params = dict(sessionId='session',toolCall=call,options=opts)
elif mode == 'namespaced':
    call = dict(toolCallId='tool',kind='execute',title='mcp_rotquant_study_status',
                rawInput=dict(wait_seconds=30))
    params = dict(sessionId='session',toolCall=call,options=opts)
else:
    update('tool_call',toolCallId='tool',title='mcp.rotquant.start_study',kind='execute',
           rawInput=dict(server='rotquant',tool='start_study',arguments=dict(tiers=['RQ1'])),
           _meta=dict(is_mcp_tool_call=True))
    call = dict(toolCallId='tool',kind='execute',status='pending')
    params = dict(sessionId='session',toolCall=call,options=opts,_meta=dict(is_mcp_tool_approval=True))
    blocked(dict(call,rawInput=dict(command='echo hidden')),_meta=dict(is_mcp_tool_approval=True))
send(id='permission',method='session/request_permission',params=params)
reply = receive()
assert reply['id']=='permission'
if mode in ('allow','claude','namespaced'):
    assert reply['result']['outcome'] == dict(outcome='selected',optionId='yes')
else:
    assert reply['result']['outcome'] == dict(outcome='cancelled')
if mode in ('cancel','hang'):
    cancel=receive()
    assert 'id' not in cancel and cancel['method']=='session/cancel' and cancel['params']['sessionId']=='session'
    update('tool_call_update',toolCallId='tool',status='failed')
    if mode=='hang': time.sleep(30)
    send(id=turn['id'], result=dict(stopReason='cancelled'))
else:
    text('done')
    send(id=turn['id'],result=dict(stopReason='end_turn'))
"#;

    fn simulate(mode: &str) -> (bool, String) {
        let cwd = std::env::temp_dir().canonicalize().unwrap();
        let mut client = start(
            Path::new("python3"),
            ["-I", "-B", "-S", "-c", PEER, mode]
                .map(String::from)
                .to_vec(),
            &cwd,
            vec![json!({"name":"rotquant","command":"fake","args":[],"env":[]})],
            "test\nprompt".into(),
            vec!["RQ1".into(), "RQ4".into()],
        )
        .unwrap();
        let mut transcript = String::new();
        let until = Instant::now() + Duration::from_secs(7);
        while Instant::now() < until {
            for event in client.poll() {
                let desc = format!("{event:?}");
                assert!(!desc.contains("hidden"));
                transcript.push_str(&desc);
                match event {
                    Event::Permission {
                        title,
                        details,
                        options,
                    } => {
                        if mode == "namespaced" {
                            assert!(title.contains("progress"));
                            assert!(details.contains("30 seconds"));
                        } else {
                            assert!(title.contains("Start"));
                            assert!(details.contains("RQ1") && !details.contains("RQ4"));
                        }
                        assert_eq!(options, vec![("yes".into(), "Allow once".into())]);
                        assert!(transcript.contains("Ready"));
                        match mode {
                            "allow" | "claude" | "namespaced" => client.decide(Some("yes".into())),
                            "unknown" => client.decide(Some("always".into())),
                            "cancel" | "hang" => client.cancel(),
                            _ => client.decide(None),
                        }
                    }
                    Event::Finished(ok, _) => {
                        assert!(client.poll().is_empty());
                        return (ok, transcript);
                    }
                    _ => {}
                }
            }
            thread::sleep(Duration::from_millis(10));
        }
        panic!("No completion from {mode} adapter");
    }

    #[test]
    fn handshake_streaming_and_explicit_permission() {
        for mode in ["allow", "claude", "namespaced", "unknown", "dismiss"] {
            let (ok, transcript) = simulate(mode);
            assert!(
                ok && transcript.contains("done")
                    && transcript.contains("[redacted]")
                    && transcript.contains("Blocked")
                    && transcript.contains("Permission"),
                "{transcript}"
            );
        }
    }

    #[test]
    fn cancel_pending_permission_and_reap_unresponsive_agent() {
        for mode in ["cancel", "hang"] {
            let (ok, transcript) = simulate(mode);
            assert!(
                !ok && transcript.contains("Cancelled")
                    && transcript.contains("Failed · mcp.rotquant.start_study"),
                "{transcript}"
            );
        }
    }

    #[test]
    fn rejects_incompatible_or_crashed_agent() {
        assert!(!simulate("crash").0);
        let (ok, text) = simulate("wrong");
        assert!(!ok && text.contains("does not support ACP v1"));
    }
}
