//! Windows' performance counters (pdh.dll), as far as reading a few of them needs: what every program together holds of a
//! card's memory (`Gpu::vram`), the lines of `engine watch` (the app's panels), and those of `vramtake` and `kbench watch`.

#[repr(C)]
struct Value {
    status: u32,
    large: i64,
}
#[repr(C)]
struct Item {
    name: *const u16,
    value: Value,
}
#[link(name = "pdh", kind = "raw-dylib")]
extern "system" {
    fn PdhOpenQueryW(source: *const u16, user: usize, query: *mut isize) -> u32;
    fn PdhAddEnglishCounterW(query: isize, path: *const u16, user: usize, counter: *mut isize) -> u32;
    fn PdhCollectQueryData(query: isize) -> u32;
    fn PdhGetFormattedCounterArrayW(counter: isize, format: u32, size: *mut u32, count: *mut u32, items: *mut Item) -> u32;
    fn PdhCloseQuery(query: isize) -> u32;
}
#[link(name = "kernel32")]
extern "system" {
    fn GetLocalTime(time: *mut [u16; 8]);
}
const LARGE: u32 = 0x400;
const DOUBLE: u32 = 0x200;
const NOCAP100: u32 = 0x8000; // a percentage past 100 as it is, as typeperf gives it
const MORE_DATA: u32 = 0x800007D2;

/// The PC's time, as NVIDIA's own tool writes it into its lists.
pub fn now() -> String {
    let mut t = [0u16; 8]; // the year, the month, the day of the week, the day, the hour, the minute, the second, the millisecond
    unsafe { GetLocalTime(&mut t) };
    format!("{}/{:02}/{:02} {:02}:{:02}:{:02}.{:03}", t[0], t[1], t[3], t[4], t[5], t[6], t[7])
}

pub struct Query {
    query: isize,
    counters: Vec<isize>, // 0 where this PC has the counter not (`each`)
}

impl Query {
    /// A query of the counters at `paths`, by their English names; None where this PC has one of them not.
    pub fn new(paths: &[&str]) -> Option<Query> {
        let mut query = 0;
        if unsafe { PdhOpenQueryW(std::ptr::null(), 0, &mut query) } != 0 {
            return None;
        }
        let mut made = Query { query, counters: vec![] }; // closed again if a counter is not there
        for path in paths {
            let wide: Vec<u16> = path.encode_utf16().chain([0]).collect();
            let mut counter = 0;
            if unsafe { PdhAddEnglishCounterW(query, wide.as_ptr(), 0, &mut counter) } != 0 {
                return None;
            }
            made.counters.push(counter);
        }
        Some(made)
    }

    /// A query of the counters at `paths`, by their English names, each where this PC has it: one it has not gives no
    /// instance when read, and the others are read all the same. None where no query can be opened.
    pub fn each(paths: &[&str]) -> Option<Query> {
        let mut query = 0;
        if unsafe { PdhOpenQueryW(std::ptr::null(), 0, &mut query) } != 0 {
            return None;
        }
        let counters = paths
            .iter()
            .map(|path| {
                let wide: Vec<u16> = path.encode_utf16().chain([0]).collect();
                let mut counter = 0;
                if unsafe { PdhAddEnglishCounterW(query, wide.as_ptr(), 0, &mut counter) } != 0 {
                    0
                } else {
                    counter
                }
            })
            .collect();
        Some(Query { query, counters })
    }

    /// Reads the counters anew; whether it could.
    pub fn collect(&self) -> bool {
        unsafe { PdhCollectQueryData(self.query) == 0 }
    }

    /// Every instance of the `i`th counter as last collected, by name.
    pub fn read(&self, i: usize) -> Vec<(String, i64)> {
        self.array(i, LARGE)
    }

    /// The same as numbers with their fractions: a rate, a percentage (past 100 as it is: a processor's utility above
    /// its base clock).
    pub fn values(&self, i: usize) -> Vec<(String, f64)> {
        self.array(i, DOUBLE | NOCAP100).into_iter().map(|(name, bits)| (name, f64::from_bits(bits as u64))).collect()
    }

    /// Every instance of the `i`th counter in the `format` asked, its value's 8 bytes as they come.
    fn array(&self, i: usize, format: u32) -> Vec<(String, i64)> {
        let (mut size, mut count) = (0u32, 0u32);
        if self.counters[i] == 0 || unsafe { PdhGetFormattedCounterArrayW(self.counters[i], format, &mut size, &mut count, std::ptr::null_mut()) } != MORE_DATA {
            return vec![];
        }
        let mut buffer = vec![0u64; (size as usize).div_ceil(8)]; // the items, then their names
        if unsafe { PdhGetFormattedCounterArrayW(self.counters[i], format, &mut size, &mut count, buffer.as_mut_ptr() as *mut Item) } != 0 {
            return vec![];
        }
        let items = unsafe { std::slice::from_raw_parts(buffer.as_ptr() as *const Item, count as usize) };
        let name = |at: *const u16| unsafe { String::from_utf16_lossy(std::slice::from_raw_parts(at, (0..).take_while(|&k| *at.add(k) != 0).count())) };
        items.iter().filter(|item| item.value.status <= 1).map(|item| (name(item.name), item.value.large)).collect()
    }
}

impl Drop for Query {
    fn drop(&mut self) {
        unsafe { PdhCloseQuery(self.query) };
    }
}
