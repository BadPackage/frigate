//! Runtime probes for optional host GPU drivers. Called only by blocking workers.
//! Driver libraries load only in a short-lived `frigate-core gpu-probe` child.
use libloading::Library;
use serde_json::{Value, json};
use std::ffi::{CStr, c_char, c_int, c_void};
use std::io::Read;
use std::os::fd::AsRawFd;
use std::process::{Command, ExitCode, Stdio};
use std::time::{Duration, Instant};

type Handle = *mut c_void;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn check(status: i32) -> Result<()> {
    if status == 0 {
        Ok(())
    } else {
        Err(format!("driver returned {status}").into())
    }
}

struct Shutdown(unsafe extern "C" fn() -> i32);
impl Drop for Shutdown {
    fn drop(&mut self) {
        unsafe {
            (self.0)();
        }
    }
}

#[repr(C)]
#[derive(Default)]
struct Utilization {
    gpu: u32,
    memory: u32,
}

// nvmlMemory_t for the unversioned nvmlDeviceGetMemoryInfo ABI.
#[repr(C)]
#[derive(Default)]
struct NvMemory {
    total: u64,
    free: u64,
    used: u64,
}

fn add_vram(stats: &mut Value, used: u64, total: u64) {
    if total > 0 && used <= total {
        stats["vram_used_mib"] = json!(used / (1024 * 1024));
        stats["vram_total_mib"] = json!(total / (1024 * 1024));
        stats["vram_percent"] = json!((used as f64 * 1000.0 / total as f64).round() / 10.0);
    }
}

pub struct Nvidia {
    pub name: String,
    pub driver: String,
    pub cuda_compute: String,
    pub vbios: String,
    pub stats: Value,
}

fn serialize_nvidia_devices(devices: Vec<Nvidia>) -> Value {
    Value::Array(
        devices
            .into_iter()
            .map(|d| {
                json!({
                    "name": d.name,
                    "driver": d.driver,
                    "cuda_compute": d.cuda_compute,
                    "vbios": d.vbios,
                    "stats": d.stats,
                })
            })
            .collect(),
    )
}

fn parse_nvidia_devices(value: Value) -> Result<Vec<Nvidia>> {
    let Value::Array(devices) = value else {
        return Err("invalid probe output".into());
    };
    Ok(devices
        .into_iter()
        .map(|d| Nvidia {
            name: d["name"].as_str().unwrap_or_default().to_string(),
            driver: d["driver"].as_str().unwrap_or_default().to_string(),
            cuda_compute: d["cuda_compute"].as_str().unwrap_or("N/A").to_string(),
            vbios: d["vbios"].as_str().unwrap_or("N/A").to_string(),
            stats: d["stats"].clone(),
        })
        .collect())
}

pub fn nvidia() -> Result<Vec<Nvidia>> {
    parse_nvidia_devices(probe("nvidia")?)
}

pub fn va_info() -> Result<String> {
    match probe("vainfo")? {
        Value::String(info) => Ok(info),
        _ => Err("invalid probe output".into()),
    }
}

fn probe(kind: &str) -> Result<Value> {
    let mut child = Command::new(std::env::current_exe()?)
        .args(["gpu-probe", kind])
        .env("LIBVA_MESSAGING_LEVEL", "0")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()?;
    let mut stdout = child.stdout.take().ok_or("probe has no stdout")?;
    let reader = std::thread::spawn(move || {
        let mut out = String::new();
        stdout.read_to_string(&mut out).map(|_| out)
    });
    let deadline = Instant::now() + Duration::from_secs(10);
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break status;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return Err("GPU probe timed out".into());
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    let out = reader.join().map_err(|_| "probe reader panicked")??;
    if !status.success() {
        return Err(format!("GPU probe failed ({status})").into());
    }
    // Drivers may print to stdout. The reply is always the last line.
    let line = out
        .lines()
        .rfind(|l| !l.trim().is_empty())
        .unwrap_or_default();
    let mut reply: Value = serde_json::from_str(line)?;
    match reply.get("error").and_then(Value::as_str) {
        Some(e) => Err(e.to_string().into()),
        None => Ok(reply["ok"].take()),
    }
}

pub fn run_probe(kind: Option<&str>) -> ExitCode {
    let result = match kind {
        Some("nvidia") => nvidia_local().map(serialize_nvidia_devices),
        Some("vainfo") => va_info_local().map(Value::String),
        _ => return ExitCode::FAILURE,
    };
    let reply = match result {
        Ok(v) => json!({ "ok": v }),
        Err(e) => json!({ "error": e.to_string() }),
    };
    println!("{reply}");
    ExitCode::SUCCESS
}

fn nvidia_local() -> Result<Vec<Nvidia>> {
    // NVML is mounted by the NVIDIA container runtime. Keep its library alive
    // through shutdown and use the versioned count and handle interfaces.
    unsafe {
        let lib = Library::new("libnvidia-ml.so.1")?;
        let init = lib.get::<unsafe extern "C" fn() -> i32>(b"nvmlInit_v2")?;
        let shutdown = lib.get(b"nvmlShutdown")?;
        let count = lib.get::<unsafe extern "C" fn(*mut u32) -> i32>(b"nvmlDeviceGetCount_v2")?;
        let handle = lib.get::<unsafe extern "C" fn(u32, *mut Handle) -> i32>(
            b"nvmlDeviceGetHandleByIndex_v2",
        )?;
        let name =
            lib.get::<unsafe extern "C" fn(Handle, *mut c_char, u32) -> i32>(b"nvmlDeviceGetName")?;
        let version = lib
            .get::<unsafe extern "C" fn(*mut c_char, u32) -> i32>(b"nvmlSystemGetDriverVersion")?;
        let utilization = lib.get::<unsafe extern "C" fn(Handle, *mut Utilization) -> i32>(
            b"nvmlDeviceGetUtilizationRates",
        )?;
        let temp = lib.get::<unsafe extern "C" fn(Handle, u32, *mut u32) -> i32>(
            b"nvmlDeviceGetTemperature",
        )?;
        let memory_info = lib
            .get::<unsafe extern "C" fn(Handle, *mut NvMemory) -> i32>(b"nvmlDeviceGetMemoryInfo")
            .ok();
        check(init())?;
        let _guard = Shutdown(*shutdown);
        let mut n = 0;
        check(count(&mut n))?;
        let mut buf = [0; 128];
        check(version(buf.as_mut_ptr(), 128))?;
        let driver = CStr::from_ptr(buf.as_ptr()).to_string_lossy().into_owned();
        let mut devices = vec![];
        for idx in 0..n {
            let mut dev = std::ptr::null_mut();
            check(handle(idx, &mut dev))?;
            check(name(dev, buf.as_mut_ptr(), 128))?;
            let mut rates = Utilization::default();
            let available = utilization(dev, &mut rates) == 0;
            let pct = |v| {
                if available {
                    format!("{v}%")
                } else {
                    "N/A%".into()
                }
            };
            let codec = |symbol: &[u8]| {
                let mut value = 0;
                let mut period = 0;
                if let Ok(query) =
                    lib.get::<unsafe extern "C" fn(Handle, *mut u32, *mut u32) -> i32>(symbol)
                    && query(dev, &mut value, &mut period) == 0
                {
                    format!("{value}%")
                } else {
                    "N/A%".into()
                }
            };
            let mut t = 0;
            let temperature = if temp(dev, 0, &mut t) == 0 {
                t.to_string()
            } else {
                "N/A".into()
            };
            let mut major: c_int = 0;
            let mut minor: c_int = 0;
            let cuda_compute = if let Ok(query) =
                lib.get::<unsafe extern "C" fn(Handle, *mut c_int, *mut c_int) -> i32>(
                    b"nvmlDeviceGetCudaComputeCapability",
                )
                && query(dev, &mut major, &mut minor) == 0
            {
                format!("{major}.{minor}")
            } else {
                "N/A".into()
            };
            let mut vbios_buf = [0 as c_char; 128];
            let vbios = if let Ok(query) = lib
                .get::<unsafe extern "C" fn(Handle, *mut c_char, u32) -> i32>(
                    b"nvmlDeviceGetVbiosVersion",
                )
                && query(dev, vbios_buf.as_mut_ptr(), vbios_buf.len() as u32) == 0
            {
                *vbios_buf.last_mut().unwrap() = 0;
                CStr::from_ptr(vbios_buf.as_ptr())
                    .to_string_lossy()
                    .into_owned()
            } else {
                "N/A".into()
            };
            // Preserve mem as memory controller activity for existing API clients.
            let mut stats = json!({
                    "vendor": "nvidia",
                    "gpu": pct(rates.gpu),
                    "mem": pct(rates.memory),
                    "enc": codec(b"nvmlDeviceGetEncoderUtilization"),
                    "dec": codec(b"nvmlDeviceGetDecoderUtilization"),
                    "temp": temperature,
            });
            let mut memory = NvMemory::default();
            if let Some(query) = &memory_info
                && query(dev, &mut memory) == 0
            {
                add_vram(&mut stats, memory.used, memory.total);
            }
            devices.push(Nvidia {
                name: CStr::from_ptr(buf.as_ptr()).to_string_lossy().into_owned(),
                driver: driver.clone(),
                cuda_compute,
                vbios,
                stats,
            });
        }
        Ok(devices)
    }
}

pub fn amd() -> Option<Value> {
    for device in glob::glob("/sys/class/drm/renderD*/device").ok()?.flatten() {
        let read = |field: &str| {
            std::fs::read_to_string(device.join(field))
                .ok()?
                .trim()
                .parse::<u64>()
                .ok()
        };
        if let (Some(busy), Some(used), Some(total)) = (
            read("gpu_busy_percent"),
            read("mem_info_vram_used"),
            read("mem_info_vram_total"),
        ) && total > 0
        {
            let mut stats = json!({"vendor":"amd","gpu":format!("{busy}%"),"mem":format!("{:.2}%",used as f64*100.0/total as f64)});
            add_vram(&mut stats, used, total);
            return Some(stats);
        }
    }
    None
}

struct Display {
    handle: Handle,
    terminate: unsafe extern "C" fn(Handle) -> i32,
}

impl Drop for Display {
    fn drop(&mut self) {
        // The guard is created after both libraries and the DRM file.
        unsafe {
            (self.terminate)(self.handle);
        }
    }
}

fn va_info_local() -> Result<String> {
    let mut last_error = None;
    for node in glob::glob("/dev/dri/renderD*")? {
        match node.map_err(Into::into).and_then(|path| probe_va(&path)) {
            Ok(info) => return Ok(info),
            Err(e) => last_error = Some(e),
        }
    }
    Err(last_error.unwrap_or_else(|| "no usable DRM render node".into()))
}

fn probe_va(path: &std::path::Path) -> Result<String> {
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)?;
    // The DRM file and both library handles must outlive the VA display.
    unsafe {
        let va = Library::new("libva.so.2")?;
        let drm = Library::new("libva-drm.so.2")?;
        let terminate = va.get::<unsafe extern "C" fn(Handle) -> i32>(b"vaTerminate")?;
        let display =
            drm.get::<unsafe extern "C" fn(i32) -> Handle>(b"vaGetDisplayDRM")?(file.as_raw_fd());
        if display.is_null() {
            return Err("no VA display".into());
        }
        let _guard = Display {
            handle: display,
            terminate: *terminate,
        };
        let init =
            va.get::<unsafe extern "C" fn(Handle, *mut i32, *mut i32) -> i32>(b"vaInitialize")?;
        let vendor =
            va.get::<unsafe extern "C" fn(Handle) -> *const c_char>(b"vaQueryVendorString")?;
        type Max = unsafe extern "C" fn(Handle) -> i32;
        type Label = unsafe extern "C" fn(i32) -> *const c_char;
        let profiles = va.get::<Max>(b"vaMaxNumProfiles")?;
        let entries = va.get::<Max>(b"vaMaxNumEntrypoints")?;
        let profile = va.get::<Label>(b"vaProfileStr")?;
        let entry = va.get::<Label>(b"vaEntrypointStr")?;
        let query = va.get::<unsafe extern "C" fn(Handle, *mut i32, *mut i32) -> i32>(
            b"vaQueryConfigProfiles",
        )?;
        let points = va.get::<unsafe extern "C" fn(Handle, i32, *mut i32, *mut i32) -> i32>(
            b"vaQueryConfigEntrypoints",
        )?;
        let (mut major, mut minor) = (0, 0);
        check(init(display, &mut major, &mut minor))?;
        let label = |p: *const c_char| {
            if p.is_null() {
                "unknown".into()
            } else {
                CStr::from_ptr(p).to_string_lossy()
            }
        };
        let mut out = format!(
            "vainfo: VA-API version: {major}.{minor}\nvainfo: Driver version: {}\nvainfo: Supported profile and entrypoints\n",
            label(vendor(display))
        );
        let mut ids = vec![0; profiles(display).max(0) as usize];
        let mut types = vec![0; entries(display).max(0) as usize];
        let mut n = 0;
        if !ids.is_empty() && !types.is_empty() && query(display, ids.as_mut_ptr(), &mut n) == 0 {
            for id in ids.into_iter().take(n.max(0) as usize) {
                let mut len = 0;
                if points(display, id, types.as_mut_ptr(), &mut len) == 0 {
                    for &kind in types.iter().take(len.max(0) as usize) {
                        out.push_str(&format!(
                            "    {} : {}\n",
                            label(profile(id)),
                            label(entry(kind))
                        ));
                    }
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vram_is_independent_of_controller_activity() {
        let mut stats = json!({"mem":"5%"});
        add_vram(&mut stats, 0, 0);
        assert!(stats.get("vram_percent").is_none());
        add_vram(&mut stats, 3 << 30, 8 << 30);
        assert_eq!(stats["mem"], "5%");
        assert_eq!(stats["vram_percent"], 37.5);
        assert_eq!(stats["vram_used_mib"], 3072);
        assert_eq!(stats["vram_total_mib"], 8192);
    }

    #[test]
    fn nvidia_probe_roundtrip_preserves_compute_and_vbios() {
        let input = vec![Nvidia {
            name: "NVIDIA GeForce RTX 4090".into(),
            driver: "550.54.14".into(),
            cuda_compute: "8.9".into(),
            vbios: "95.02.3C.00.01".into(),
            stats: json!({ "vendor": "nvidia", "gpu": "12%" }),
        }];

        let wire = serialize_nvidia_devices(input);
        let parsed = parse_nvidia_devices(wire).expect("valid probe array");
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].name, "NVIDIA GeForce RTX 4090");
        assert_eq!(parsed[0].driver, "550.54.14");
        assert_eq!(parsed[0].cuda_compute, "8.9");
        assert_eq!(parsed[0].vbios, "95.02.3C.00.01");
        assert_eq!(parsed[0].stats["gpu"], json!("12%"));
    }
}
