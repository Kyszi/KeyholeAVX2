//! The engine's commands, which main.rs reads from the command line and calls: the checks against
//! a reference (checks.rs), `tokens` and `keep` (tools.rs), the chat (chat.rs), the server
//! (serve.rs), and what a process puts on this PC for the app's panels (watch.rs); and their flags
//! (flags.rs).

pub mod chat;
pub mod flags;
pub mod inspect;
pub mod checks;
#[cfg(windows)]
pub mod job;
#[cfg(not(windows))]
pub mod job {
    pub fn job(_args: &[String]) -> std::io::Result<()> {
        Err(std::io::Error::new(std::io::ErrorKind::Unsupported, "engine job is not supported on this platform yet (it uses Windows job objects)"))
    }
}
pub mod serve;
pub mod tune;
pub mod tools;
#[cfg(windows)]
pub mod watch;
#[cfg(not(windows))]
pub mod watch {
    pub fn watch(_args: &[String]) -> std::io::Result<()> {
        Err(std::io::Error::new(std::io::ErrorKind::Unsupported, "engine watch reads Windows' counters; on Linux the app reads the kernel's files itself (app/pc-linux.mjs)"))
    }
}
