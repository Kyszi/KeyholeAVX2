//! One app at a time, and the message box. The first start holds a named mutex for as long as it runs, its host's end
//! included. A second start brings the first one's window to the front and ends; if the first one has no window any
//! more (it is closing, and its host is stopping the engine), the second waits for it to end, then starts. If the first
//! one's host waits for Claude Code's terminal, which keeps the engine until it is closed (`waits`), the second says so
//! and ends.
//!
//! On Linux the same, without Windows' mutex and window class: the first start holds a lock file in the user's runtime
//! folder for as long as it runs, and listens on a socket beside it; a second start says so on the socket, and the
//! first brings its window to the front. Its message box is GTK's.

/// The window's class, by which a second start finds it (Windows; Linux has no window classes to find).
pub const CLASS: &str = "Keyhole.App";

/// What a second start says while the first one's host waits for Claude Code's terminal.
const WAITS: &str = "Keyhole is still running for Claude Code: its window was closed while Claude Code's terminal was open, and the engine stays until that terminal is closed. Close the terminal, then start Keyhole again.";

/// The mark of a host that waits for Claude Code's terminal: a file in the app's data folder, there while it waits.
fn mark() -> std::path::PathBuf {
    data().join("Keyhole").join("claude-waits")
}

/// Marks, or unmarks, that this program's host waits for Claude Code's terminal before it ends, for a second start to
/// read. A mark left by a start that ended without removing it is removed by the next start that holds the app.
pub fn waits(on: bool) {
    let mark = mark();
    if on {
        let _ = mark.parent().map(std::fs::create_dir_all);
        let _ = std::fs::write(&mark, "");
    } else {
        let _ = std::fs::remove_file(&mark);
    }
}

/// Whether the start that holds the app has marked that its host waits for Claude Code's terminal.
fn waiting() -> bool {
    mark().is_file()
}

#[cfg(windows)]
pub use self::windows::*;
#[cfg(target_os = "linux")]
pub use self::linux::*;

#[cfg(windows)]
mod windows {
    use super::CLASS;
    use core::ffi::c_void;
    use std::ptr::null;

    const MUTEX: &str = "Local\\Keyhole.App";
    const ERROR_ALREADY_EXISTS: u32 = 183;
    const WAIT_TIMEOUT: u32 = 0x102;
    const SW_RESTORE: i32 = 9;

    /// A start finds Keyhole's files missing.
    pub const NOT_BESIDE: &str = "Keyhole's files are not beside Keyhole.exe. Unpack the whole zip, and start Keyhole.exe from the folder it made.";
    /// What the window needs, said when it could not open.
    pub const NEEDS: &str = "It needs WebView2, which Windows 11 has.";

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateMutexW(attributes: *const c_void, owned: i32, name: *const u16) -> *mut c_void;
        fn GetLastError() -> u32;
        fn WaitForSingleObject(handle: *mut c_void, ms: u32) -> u32;
    }

    #[link(name = "user32")]
    extern "system" {
        fn FindWindowW(class: *const u16, title: *const u16) -> *mut c_void;
        fn IsIconic(window: *mut c_void) -> i32;
        fn ShowWindow(window: *mut c_void, how: i32) -> i32;
        fn SetForegroundWindow(window: *mut c_void) -> i32;
        fn MessageBoxW(window: *mut c_void, text: *const u16, caption: *const u16, kind: u32) -> i32;
    }

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(Some(0)).collect()
    }

    /// The folder the app's own data is under (its window's WebView2 data): %LOCALAPPDATA%, as the host has it.
    pub fn data() -> std::path::PathBuf {
        std::path::PathBuf::from(std::env::var_os("LOCALAPPDATA").unwrap_or_default())
    }

    /// Whether this start goes on: true once it holds the app, false when it has brought the first one's window to the
    /// front, or said that the first one runs on for Claude Code. The mutex is never released: it goes with this process.
    pub fn hold() -> bool {
        // Safety: the strings are NUL-terminated UTF-16 that live through each call; the handles are the system's.
        unsafe {
            let mutex = CreateMutexW(null(), 1, wide(MUTEX).as_ptr());
            if mutex.is_null() || GetLastError() != ERROR_ALREADY_EXISTS {
                super::waits(false);
                return true;
            }
            let window = FindWindowW(wide(CLASS).as_ptr(), null());
            if !window.is_null() {
                if IsIconic(window) != 0 {
                    ShowWindow(window, SW_RESTORE);
                }
                SetForegroundWindow(window);
                return false;
            }
            // The first one is closing: it ends within crate::HOST_ENDS and a little more, unless its host waits for
            // Claude Code's terminal (marked a moment after its window closed: looked for while this one waits).
            for _ in 0..200 {
                if super::waiting() {
                    say(super::WAITS);
                    return false;
                }
                if WaitForSingleObject(mutex, 200) != WAIT_TIMEOUT {
                    super::waits(false);
                    return true;
                }
            }
            true
        }
    }

    /// Windows finds the first one's window by its class (FindWindowW): nothing to listen for.
    pub fn listen(_app: &tauri::AppHandle) {}

    /// A message box with this text and an OK button (an error's icon).
    pub fn say(text: &str) {
        // Safety: both strings are NUL-terminated UTF-16 that live through the call; no owner window.
        unsafe { MessageBoxW(core::ptr::null_mut(), wide(text).as_ptr(), wide("Keyhole").as_ptr(), 0x10) };
    }

    /// The message box, from a thread that is not the window's: Windows' takes any thread.
    pub fn tell(_app: &tauri::AppHandle, text: &str) {
        say(text);
    }
}

#[cfg(target_os = "linux")]
mod linux {
    use std::fs::{self, File, OpenOptions};
    use std::io::{Read, Write};
    use std::os::unix::fs::PermissionsExt;
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::path::PathBuf;
    use std::sync::OnceLock;
    use std::time::{Duration, Instant};
    use tauri::{AppHandle, Manager};
    use tauri_plugin_dialog::{DialogExt, MessageDialogKind};

    /// A start finds Keyhole's files missing.
    pub const NOT_BESIDE: &str = "Keyhole's files are not beside this program. Unpack the whole archive, and start Keyhole from the folder it made, or build it in a clone (app/native).";
    /// What the window needs, said when it could not open.
    pub const NEEDS: &str = "It needs WebKitGTK 4.1 (libwebkit2gtk-4.1-0 on Debian and Ubuntu, webkit2gtk4.1 on Fedora, webkit2gtk-4.1 on Arch).";

    /// The lock, held open for as long as this process runs: its lock goes with the process, as Windows' mutex does.
    static HELD: OnceLock<File> = OnceLock::new();

    /// The folder the app's own data is under (its window's WebKit data), as the host has it (app/common.mjs, `DATA`):
    /// $XDG_DATA_HOME where that is a whole path, else ~/.local/share.
    pub fn data() -> PathBuf {
        if let Some(dir) = std::env::var_os("XDG_DATA_HOME").map(PathBuf::from).filter(|d| d.is_absolute()) {
            return dir;
        }
        PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(".local").join("share")
    }

    /// The user's runtime folder (XDG_RUNTIME_DIR), else a folder of this user's own under the temporary one.
    fn runtime() -> PathBuf {
        if let Some(dir) = std::env::var_os("XDG_RUNTIME_DIR").filter(|d| !d.is_empty()) {
            return PathBuf::from(dir);
        }
        // Safety: getuid has no preconditions.
        let dir = std::env::temp_dir().join(format!("keyhole-{}", unsafe { libc::getuid() }));
        if fs::create_dir_all(&dir).is_ok() {
            let _ = fs::set_permissions(&dir, fs::Permissions::from_mode(0o700));
        }
        dir
    }

    fn lock_file() -> PathBuf {
        runtime().join("keyhole-app.lock")
    }

    fn socket() -> PathBuf {
        runtime().join("keyhole-app.sock")
    }

    /// Whether this start goes on: true once it holds the app, false when the first one has been told to bring its
    /// window to the front, or said to run on for Claude Code. If the first one has no window any more (it is closing),
    /// this one waits for it to end.
    pub fn hold() -> bool {
        let Ok(file) = OpenOptions::new().create(true).truncate(false).write(true).open(lock_file()) else {
            return true; // no runtime folder to hold the app in: this one runs
        };
        if file.try_lock().is_ok() {
            let _ = HELD.set(file);
            super::waits(false);
            return true;
        }
        if let Ok(mut first) = UnixStream::connect(socket()) {
            let _ = first.set_read_timeout(Some(Duration::from_secs(2)));
            let mut said = [0u8; 2];
            if first.write_all(b"show\n").is_ok() && first.read(&mut said).is_ok_and(|n| n > 0) {
                return false; // the first one's window is in front now
            }
        }
        // The first one is closing: it ends within crate::HOST_ENDS and a little more, unless its host waits for Claude
        // Code's terminal (marked a moment after its window closed: looked for while this one waits).
        let t0 = Instant::now();
        while t0.elapsed() < Duration::from_secs(40) {
            if file.try_lock().is_ok() {
                let _ = HELD.set(file);
                super::waits(false);
                return true;
            }
            if super::waiting() {
                say(super::WAITS);
                return false;
            }
            std::thread::sleep(Duration::from_millis(200));
        }
        true
    }

    /// Listens for a second start's word, and brings this window to the front for each.
    pub fn listen(app: &AppHandle) {
        if HELD.get().is_none() {
            return; // not the app's holder (`--url`): no second start looks for this one
        }
        let path = socket();
        let _ = fs::remove_file(&path); // a socket left by a run that ended without removing it: this one holds the lock
        let Ok(listener) = UnixListener::bind(&path) else { return };
        let app = app.clone();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                let mut said = [0u8; 8];
                if !stream.read(&mut said).is_ok_and(|n| n > 0) {
                    continue;
                }
                let shown = app.get_webview_window("main").is_some_and(|window| {
                    let _ = window.unminimize();
                    let _ = window.show();
                    window.set_focus().is_ok()
                });
                if shown {
                    let _ = stream.write_all(b"ok");
                }
            }
        });
    }

    /// A message box with this text and an OK button (an error's icon), before the app's window is there.
    pub fn say(text: &str) {
        eprintln!("Keyhole: {text}");
        use gtk::prelude::*;
        if gtk::init().is_err() {
            return; // no display: the line above is all there is
        }
        let dialog = gtk::MessageDialog::new(None::<&gtk::Window>, gtk::DialogFlags::MODAL, gtk::MessageType::Error, gtk::ButtonsType::Ok, text);
        dialog.set_title("Keyhole");
        dialog.run();
        dialog.close();
        while gtk::events_pending() {
            gtk::main_iteration();
        }
    }

    /// The message box, from a thread that is not the window's: through the app's dialogs, which GTK needs.
    pub fn tell(app: &AppHandle, text: &str) {
        eprintln!("Keyhole: {text}");
        app.dialog().message(text).title("Keyhole").kind(MessageDialogKind::Error).blocking_show();
    }
}
