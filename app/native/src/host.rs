//! The app's host: `node app/main.mjs --app --shell` in Keyhole's folder, with no console, what it writes to its standard
//! error going to results\cache\app.log. On its standard output it says, a line of JSON each, its page's address
//! (`{"address": URL}`) and each dialog it needs (`{"dialog": "folder" or "file", "id": N, "from": PATH}`), which is
//! answered on its standard input (`{"id": N, "path": PATH, or "" if it was cancelled}`). After the window's close
//! button has asked the page (window.rs), it says `{"closing": "asking"}` while the person is asked about an edit not
//! saved, and `{"close": true}` when the window may close. When its standard input ends, the host quits: it stops the
//! engine and ends (app/host/shell.mjs). While Claude Code's terminal keeps the engine, the host says
//! `{"waiting": "claude"}` before it ends, and `{"waiting": ""}` once that terminal is closed.
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
#[cfg(windows)]
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tauri::{AppHandle, Manager, Url};
use tauri_plugin_dialog::DialogExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// The Node.js a release carries beside the app (runtime\node.exe; runtime/bin/node or runtime/node on Linux), and
/// what is said when none starts.
#[cfg(windows)]
const NODE: &[&str] = &["node.exe"];
#[cfg(not(windows))]
const NODE: &[&str] = &["bin/node", "node"];
#[cfg(windows)]
const NO_NODE: &str = "The release carries it in runtime\\node.exe; a clone needs Node.js on the PATH.";
#[cfg(not(windows))]
const NO_NODE: &str = "A release carries it in runtime/bin/node; a clone needs Node.js (18.17 or newer) on the PATH.";
#[cfg(windows)]
const ENDED: &str = "Keyhole's host ended before its window could show it: results\\cache\\app.log in Keyhole's folder says why.";
#[cfg(not(windows))]
const ENDED: &str = "Keyhole's host ended before its window could show it: results/cache/app.log in Keyhole's folder says why.";

pub struct Host {
    child: Mutex<Child>,
    input: Mutex<Option<ChildStdin>>,
    output: Mutex<Option<ChildStdout>>,
    /// Whether the host waits for Claude Code's terminal before it ends (`{"waiting": "claude"}`).
    waiting: AtomicBool,
}

/// Keyhole's folder: the one this program is in, or in a clone the nearest above it that holds app\main.mjs (the
/// build's app\native\target\release).
pub fn home() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    exe.ancestors().skip(1).find(|dir| dir.join("app").join("main.mjs").is_file()).map(Path::to_path_buf)
}

impl Host {
    /// Starts the host, `more` added to its arguments.
    pub fn start(home: &Path, more: &[String]) -> Result<Arc<Host>, String> {
        let node = NODE.iter().map(|n| home.join("runtime").join(n)).find(|n| n.is_file()).unwrap_or_else(|| PathBuf::from("node"));
        let logs = home.join("results").join("cache");
        let _ = fs::create_dir_all(&logs);
        // Opened to append, never emptied here: the host keeps the last run's lines in results\cache\logs and then
        // empties it (app/logs.mjs, `restartLog`).
        let errors = OpenOptions::new().create(true).append(true).open(logs.join("app.log")).map(Stdio::from).unwrap_or_else(|_| Stdio::null());
        let mut command = Command::new(&node);
        command.arg(home.join("app").join("main.mjs")).args(["--app", "--shell"]).args(more).current_dir(home).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(errors);
        #[cfg(windows)]
        command.creation_flags(CREATE_NO_WINDOW);
        let mut child = command.spawn().map_err(|e| format!("Keyhole could not start Node.js ({}): {e}. {NO_NODE}", node.display()))?;
        let (input, output) = (child.stdin.take(), child.stdout.take());
        Ok(Arc::new(Host { child: Mutex::new(child), input: Mutex::new(input), output: Mutex::new(output), waiting: AtomicBool::new(false) }))
    }

    /// Writes a line to the host's standard input, unless it has been let go of.
    fn answer(&self, line: &str) {
        if let Some(input) = self.input.lock().unwrap().as_mut() {
            let _ = writeln!(input, "{line}").and_then(|_| input.flush());
        }
    }

    /// Lets go of the host: its standard input ends, and it quits.
    pub fn release(&self) {
        self.input.lock().unwrap().take();
    }

    /// Waits for the host to end, and ends it if it is still there `limit` after it was let go of, or after it last said
    /// that it waits for Claude Code (its engine then ends with it). While it waits for Claude Code's terminal, which
    /// keeps the engine until it is closed (docs/app.md, "Claude Code"), there is no limit.
    pub fn wait(&self, limit: Duration) {
        let mut t0 = Instant::now();
        while matches!(self.child.lock().unwrap().try_wait(), Ok(None)) {
            if self.waiting.load(SeqCst) {
                t0 = Instant::now();
            } else if t0.elapsed() > limit {
                let _ = self.child.lock().unwrap().kill();
                return;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }
}

/// Reads the host's lines until it ends: shows its page once it says its address, and opens each dialog it asks for.
/// A host that ends before it said its address is said so in a message box, and the app ends; one that ends later
/// leaves the window, whose page then says that the host does not answer.
pub fn follow(app: AppHandle, host: Arc<Host>) {
    let Some(output) = host.output.lock().unwrap().take() else { return };
    let mut shown = false;
    for line in BufReader::new(output).lines() {
        let Ok(line) = line else { break };
        let Ok(said) = serde_json::from_str::<serde_json::Value>(&line) else { continue };
        if let Some(address) = said["address"].as_str().and_then(|a| Url::parse(a).ok()) {
            shown = crate::window::show(&app, address);
        } else if said["close"] == true {
            crate::window::release(&app);
        } else if said["closing"] == "asking" {
            crate::window::heard();
        } else if let Some(what) = said["waiting"].as_str() {
            host.waiting.store(what == "claude", SeqCst);
            crate::one::waits(what == "claude"); // a second start says why it does not start (one.rs)
        } else if let Some(kind) = said["dialog"].as_str() {
            let (app, host, file, id, from) = (app.clone(), Arc::clone(&host), kind == "file", said["id"].clone(), said["from"].as_str().unwrap_or("").to_string());
            // A dialog waits for the person: on a thread of its own, so that the host's other lines are read meanwhile.
            std::thread::spawn(move || {
                let path = dialog(&app, file, &from);
                host.answer(&serde_json::json!({ "id": id, "path": path }).to_string());
            });
        }
    }
    if !shown {
        crate::one::tell(&app, ENDED);
        app.exit(1);
    }
}

/// Windows' dialog for a folder, or with `file` for a GGUF file (a LoRA adapter), in front of the window and opened at
/// `from`: the path chosen, or "" if it was cancelled.
fn dialog(app: &AppHandle, file: bool, from: &str) -> String {
    let Some(window) = app.get_webview_window("main") else { return String::new() };
    let mut asked = app.dialog().file().set_parent(&window);
    if !from.is_empty() {
        asked = asked.set_directory(from);
    }
    let chosen = if file {
        asked.set_title("A LoRA adapter").add_filter("GGUF files", &["gguf"]).add_filter("All files", &["*"]).blocking_pick_file()
    } else {
        asked.set_title("Choose a folder").blocking_pick_folder()
    };
    chosen.and_then(|path| path.into_path().ok()).map(|path| path.display().to_string()).unwrap_or_default()
}
