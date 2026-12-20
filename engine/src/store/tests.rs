use super::{held, own_rooms, smaller};
use crate::kquants::Kq;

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

/// RAM that keeps each expert at its own size holds as many as fit it whichever they are: the largest are counted
/// first, and past every expert of the model, slots of the largest's size.
#[test]
fn ram_holds_experts_at_their_own_sizes() {
    const MB: usize = 1 << 20;
    let each = [MB, 3 * MB]; // two layers of 4 experts
    assert_eq!(held(&each, 4, 3 * MB, 5 * MB), 1); // one of 3 MB; the 2 MB left hold no second of them
    assert_eq!(held(&each, 4, 3 * MB, 12 * MB), 4);
    assert_eq!(held(&each, 4, 3 * MB, 14 * MB), 6);
    assert_eq!(held(&each, 4, 3 * MB, 16 * MB), 8); // every expert
    assert_eq!(held(&each, 4, 3 * MB, 22 * MB), 10);
    // Layers of one size: what slots of that size hold.
    assert_eq!(held(&[2 * MB; 3], 4, 2 * MB, 17 * MB), 8);
}

/// Only a file with a packing under 4 bits whose layers differ keeps each expert at its own size, and only where
/// that is asked for: the files of 4 bits and more keep whole slots, as before.
#[test]
fn only_files_under_four_bits_keep_experts_at_their_own_sizes() {
    let (four, mixed, low) = ([Kq::Iq4xs, Kq::Iq4xs, Kq::Q4k], [Kq::Q5k, Kq::Q5k, Kq::Q6k], [Kq::Q3k, Kq::Q3k, Kq::Q2k]);
    assert!(!own_rooms(&[four, mixed], &[100, 200], true)); // UD-Q4_K_M's kind: layers that differ, 4 bits and more
    assert!(!own_rooms(&[low, low], &[100, 100], true)); // under 4 bits, every layer of one size
    assert!(own_rooms(&[four, low], &[200, 100], true));
    assert!(!own_rooms(&[four, low], &[200, 100], false)); // and only where it is asked for
}

/// The Linux memory and file calls, on their own: no model and no GPU.
#[cfg(target_os = "linux")]
mod linux {
    use super::super::{memlock_limit, open_unbuffered, VirtualAlloc, VirtualFree, VirtualLock};

    /// A reservation's pages, as a slot that keeps only its expert's takes them and gives them back (`settle`).
    #[test]
    fn a_reservation_takes_and_gives_back_its_pages() {
        unsafe {
            let ram = VirtualAlloc(std::ptr::null_mut(), 1 << 20, 0x2000, 4);
            assert!(!ram.is_null());
            assert_eq!(VirtualAlloc(ram.add(4096), 8192, 0x1000, 4), ram.add(4096)); // pages inside it: the same address
            *ram.add(4096) = 7;
            assert_eq!(VirtualFree(ram.add(4096), 8192, 0x4000), 1);
            assert_eq!(*ram.add(4096), 0); // given back: a fresh page when it is next read
            assert_eq!(VirtualFree(ram, 0, 0x8000), 1);
        }
    }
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
