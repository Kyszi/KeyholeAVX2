//! Keyhole.exe: the Keyhole app in a window of its own. It starts the app's host (`node app/main.mjs --app --shell`,
//! with the Node.js beside it in runtime\ or the one on the PATH) with no console, shows the host's page in a WebView2
//! window, opens Windows' folder and file dialogs when the host asks for them, and, when the window is closed, lets go
//! of the host, which then stops the engine and ends as it does when the Edge window it can open instead is closed. A
//! host whose engine Claude Code's terminal still uses ends only once that terminal is closed, and this program with it.
//! One app at a time: a second start brings the first one's window to the front. An update the PC cut short is
//! finished before the host starts (update.rs).
//!
//!   Keyhole.exe [ARGS]           the app; ARGS go to app/main.mjs (--settings FILE, --chats DIR)
//!   Keyhole.exe --url ADDRESS    the window alone, on a host that runs already and waits for its window to claim it
//!                                (the app's checks measure and draw the window so, over a host of their own)
//!
//! What it cannot do, it says in a message box.
#![windows_subsystem = "windows"]

mod host;
mod one;
mod update;
mod window;

use std::sync::Arc;
use std::time::Duration;
use tauri::{RunEvent, Url};

/// How long a closed window waits for its host to stop the engine and end, before ending it; counted again from the end
/// of a wait for Claude Code's terminal, which has no limit (host.rs, `wait`).
const HOST_ENDS: Duration = Duration::from_secs(30);

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let alone = args.iter().position(|a| a == "--url").map(|at| args.get(at + 1).and_then(|a| Url::parse(a).ok()));
    let data = one::data().join("Keyhole");
    let (first, host) = match alone {
        Some(Some(address)) => (address, None),
        Some(None) => return one::say("Keyhole.exe --url needs the address of a host, as http://127.0.0.1:PORT/."),
        None => {
            if !one::hold() {
                return; // the first one's window is in front now
            }
            let Some(home) = host::home() else {
                return one::say(one::NOT_BESIDE);
            };
            // An update cut short is finished first, while this program holds the app, so that the host starts whole.
            update::finish(&home);
            match host::Host::start(&home, &args) {
                Ok(host) => (Url::parse("about:blank").unwrap(), Some(host)),
                Err(why) => return one::say(&why),
            }
        }
    };
    if host.is_none() {
        let _ = window::HOST.set(first.clone());
        // A host of another's (the app's checks): no line of its own reaches this program, so the window closes at once.
        window::RELEASED.store(true, std::sync::atomic::Ordering::SeqCst);
    }
    let started = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .setup({
            let host = host.clone();
            move |app| {
                window::open(app.handle(), first, data.join("window"))?;
                one::listen(app.handle()); // Linux: a second start's word, to bring this window to the front
                if let Some(host) = host {
                    let app = app.handle().clone();
                    std::thread::spawn(move || host::follow(app, host));
                }
                Ok(())
            }
        })
        .build(tauri::generate_context!());
    let app = match started {
        Ok(app) => app,
        Err(e) => {
            if let Some(host) = &host {
                host.release();
            }
            return one::say(&format!("Keyhole could not open its window: {e}. {}", one::NEEDS));
        }
    };
    app.run(move |app, event| {
        // The window was closed: the host is let go of, stops the engine and ends; this program ends after it, and
        // holds the app (one::hold) until then.
        if let (RunEvent::ExitRequested { code: None, api, .. }, Some(host)) = (&event, &host) {
            api.prevent_exit();
            host.release();
            let (app, host) = (app.clone(), Arc::clone(host));
            std::thread::spawn(move || {
                host.wait(HOST_ENDS);
                one::waits(false);
                app.exit(0);
            });
        }
    });
}
