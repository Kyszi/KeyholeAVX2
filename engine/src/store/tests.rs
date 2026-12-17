use super::smaller;

#[test]
fn a_store_that_cannot_be_locked_takes_less_room() {
    const GB: usize = 1 << 30;
    let (mut tried, mut now) = (vec![], 24 * GB);
    while let Some(less) = smaller(24 * GB, now) {
        tried.push(less / GB);
        now = less;
    }
    assert_eq!(tried, [23, 22, 21, 20, 19, 18]); // down to three quarters of the room asked for
    assert_eq!(smaller(GB, GB), None); // one GB: nothing less to take
    assert_eq!(smaller(GB / 2, GB / 2), None);
}

/// The Linux memory and file calls, on their own: no model and no GPU.
#[cfg(target_os = "linux")]
mod linux {
    use super::super::{memlock_limit, open_unbuffered, VirtualAlloc, VirtualFree, VirtualLock};
    use std::os::unix::io::AsRawFd;

    #[test]
    fn an_allocation_is_zeroed_written_and_given_back() {
        unsafe {
            let ram = VirtualAlloc(std::ptr::null_mut(), 1 << 20, 0x3000, 4);
            assert!(!ram.is_null());
            assert_eq!(*ram, 0);
            *ram.add((1 << 20) - 1) = 7;
            assert_eq!(VirtualFree(ram, 0, 0x8000), 1);
        }
    }

    #[test]
    fn a_lock_past_the_limit_fails() {
        // Where the limit is raised past a gigabyte there is nothing cheap to ask for here.
        let Some(limit) = memlock_limit().filter(|l| *l < 1 << 30) else { return };
        let size = (limit as usize + 4096).next_multiple_of(4096);
        unsafe {
            let ram = VirtualAlloc(std::ptr::null_mut(), size, 0x3000, 4);
            assert!(!ram.is_null());
            assert_eq!(VirtualLock(ram, size), 0, "a lock past RLIMIT_MEMLOCK is a failure, not a success");
            VirtualFree(ram, 0, 0x8000);
        }
    }

    #[test]
    fn an_unbuffered_handle_carries_o_direct() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(".o-direct-test-{}", std::process::id()));
        std::fs::write(&path, vec![0u8; 8192]).unwrap();
        let file = open_unbuffered(&path).unwrap();
        let flags = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GETFL) };
        let _ = std::fs::remove_file(&path);
        assert!(flags & libc::O_DIRECT != 0, "the handle is unbuffered where the filesystem takes it (flags {flags:#x})");
    }

    #[test]
    fn a_missing_file_is_its_own_error() {
        let e = open_unbuffered(std::path::Path::new("/nonexistent/keyhole-model.gguf")).unwrap_err();
        assert_eq!(e.raw_os_error(), Some(libc::ENOENT));
    }
}
