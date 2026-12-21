//! Worker-thread snapshots. Percentages span 0–100, sizes are bytes.
//! Unsupported counters and the first CPU interval stay absent.

#[derive(Clone, Debug, Default)]
pub struct Sample {
    pub cpu: Option<f32>,
    pub gpu: Option<f32>,
    pub total: Option<u64>,
    pub available: Option<u64>,
    pub disk_free: Option<u64>,
}

#[cfg(not(target_os = "macos"))]
pub fn sample() -> Sample {
    Sample::default()
}

#[cfg(target_os = "macos")]
pub use mac::sample;

#[cfg(target_os = "macos")]
mod mac {
    use super::Sample;
    use std::{
        ffi::CString,
        mem::MaybeUninit,
        os::unix::ffi::OsStrExt,
        process::{Command, Stdio},
        sync::{Mutex, OnceLock},
    };

    type Ticks = [u32; libc::CPU_STATE_MAX as usize];

    // Public Mach entry point in libSystem, declared by mach/mach_init.h.
    unsafe extern "C" {
        fn mach_host_self() -> libc::host_t;
    }

    fn busy(prev: Ticks, now: Ticks) -> Option<f32> {
        // HOST_CPU_LOAD_INFO supplies cumulative 32-bit ticks across all CPUs.
        let elapsed = std::array::from_fn::<_, 4, _>(|i| u64::from(now[i].wrapping_sub(prev[i])));
        let total = elapsed.iter().sum::<u64>();
        let active = total - elapsed[libc::CPU_STATE_IDLE as usize];
        (total != 0).then(|| 100. * active as f32 / total as f32)
    }

    fn cpu(host: libc::host_t) -> Option<f32> {
        static PREV: Mutex<Option<Ticks>> = Mutex::new(None);
        let mut prev = PREV.lock().ok()?;
        let mut ticks = Ticks::default();
        let mut count = libc::HOST_CPU_LOAD_INFO_COUNT;
        // SAFETY: the host CPU load record is exactly CPU_STATE_MAX natural_t values.
        let result = unsafe {
            libc::host_statistics(
                host,
                libc::HOST_CPU_LOAD_INFO,
                ticks.as_mut_ptr().cast(),
                &mut count,
            )
        };
        if result != libc::KERN_SUCCESS || count != libc::HOST_CPU_LOAD_INFO_COUNT {
            *prev = None;
            return None;
        }
        busy(prev.replace(ticks)?, ticks)
    }

    fn sysconf(key: libc::c_int) -> Option<u64> {
        // SAFETY: these sysconf queries take no pointer arguments.
        let value = unsafe { libc::sysconf(key) };
        (value > 0).then_some(value as u64)
    }

    fn available(host: libc::host_t, page: u64) -> Option<u64> {
        let mut info = MaybeUninit::<libc::vm_statistics64>::zeroed();
        let mut count = libc::HOST_VM_INFO64_COUNT;
        // SAFETY: count is the size of vm_statistics64 in Mach integer_t units.
        let result = unsafe {
            libc::host_statistics64(
                host,
                libc::HOST_VM_INFO64,
                info.as_mut_ptr().cast(),
                &mut count,
            )
        };
        if result != libc::KERN_SUCCESS || count < libc::HOST_VM_INFO64_COUNT {
            return None;
        }
        // SAFETY: the kernel returned a complete record of integer counters.
        let info = unsafe { info.assume_init() };
        // Estimate reclaimable cache, bounded by inactive and file-backed pages.
        // mach/vm_statistics.h already includes speculative pages in free_count.
        // Metal allocation limits may reduce this estimate further.
        let file_cache = info
            .external_page_count
            .saturating_sub(info.speculative_count);
        let reclaimable = info.inactive_count.min(file_cache);
        (u64::from(info.free_count) + u64::from(reclaimable)).checked_mul(page)
    }

    fn disk_free() -> Option<u64> {
        let path =
            std::env::var_os("ROTQUANT_ROOT").unwrap_or_else(|| env!("CARGO_MANIFEST_DIR").into());
        let path = CString::new(path.as_bytes()).ok()?;
        let mut fs = MaybeUninit::<libc::statfs>::uninit();
        // SAFETY: a nul-terminated path and an out-pointer for a complete statfs.
        if unsafe { libc::statfs(path.as_ptr(), fs.as_mut_ptr()) } != 0 {
            return None;
        }
        // SAFETY: statfs returned success. f_bavail excludes reserved blocks.
        let fs = unsafe { fs.assume_init() };
        fs.f_bavail.checked_mul(u64::from(fs.f_bsize))
    }

    fn utilization(text: &str) -> Option<f32> {
        let mut counters = text
            .lines()
            .filter(|line| line.contains("\"PerformanceStatistics\""))
            .filter_map(|line| line.split_once("\"Device Utilization %\""));
        let (_, tail) = counters.next()?;
        if counters.next().is_some() {
            return None;
        }
        let value = tail
            .trim_start()
            .strip_prefix('=')?
            .split([',', '}'])
            .next()?
            .trim()
            .parse::<f32>()
            .ok()?;
        (0.0..=100.0).contains(&value).then_some(value)
    }

    fn gpu() -> Option<f32> {
        // AGXAccelerator publishes aggregate device utilization on Apple Silicon.
        // Consume the registry data locally and retain only that percentage.
        let result = Command::new("/usr/sbin/ioreg")
            .args(["-r", "-c", "AGXAccelerator", "-l", "-d", "1"])
            .env_clear()
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
            .ok()?;
        if !result.status.success() {
            return None;
        }
        utilization(&String::from_utf8_lossy(&result.stdout))
    }

    pub fn sample() -> Sample {
        // Keep a single host send right for the process lifetime.
        static HOST: OnceLock<libc::host_t> = OnceLock::new();
        // SAFETY: mach_host_self takes no arguments.
        let host = *HOST.get_or_init(|| unsafe { mach_host_self() });
        let page = sysconf(libc::_SC_PAGESIZE);
        let total = page.and_then(|size| sysconf(libc::_SC_PHYS_PAGES)?.checked_mul(size));
        let available = page
            .and_then(|size| available(host, size))
            .filter(|n| total.is_none_or(|max| *n <= max));
        Sample {
            cpu: cpu(host),
            gpu: gpu(),
            total,
            available,
            disk_free: disk_free(),
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn interval_usage_handles_rollover_and_missing_ticks() {
            assert_eq!(busy([0; 4], [0; 4]), None);
            assert_eq!(busy([u32::MAX, 0, 0, 0], [0, 0, 3, 0]), Some(25.));
            assert_eq!(busy([0; 4], [0, 0, 9, 0]), Some(0.));
        }

        #[test]
        fn only_a_unique_device_counter_is_reported() {
            let record = r#""PerformanceStatistics" = {"Renderer Utilization %"=91,"Device Utilization %"=18}"#;
            assert_eq!(utilization(record), Some(18.));
            assert_eq!(utilization(&record.replace("18", "0")), Some(0.));
            assert_eq!(utilization(&record.replace("18", "101")), None);
            assert_eq!(utilization(&record.replace("Device", "Tiler")), None);
            assert_eq!(utilization(&format!("{record}\n{record}")), None);
        }
    }
}
