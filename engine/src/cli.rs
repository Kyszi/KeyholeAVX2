//! The engine's commands, which main.rs reads from the command line and calls: the checks against
//! a reference (checks.rs), `tokens` and `keep` (tools.rs), the chat (chat.rs), and the server
//! (serve.rs).

pub mod chat;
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
pub mod tools;
