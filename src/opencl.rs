// OpenCL 1.2 is loaded at runtime. CPU-only systems need no OpenCL SDK or
// Rust dependencies. Handles and buffers are exclusively owned by Gpu.
use crate::logging::log;
use crate::pow::{CHALLENGE_SIZE, Challenge};
use std::ffi::{CString, c_char, c_int, c_void};
use std::ptr::{null, null_mut};

// Nonces per batch. A batch cannot be interrupted, so it has to be short.
pub const BATCH: usize = 4096;
// Characters of the compiler log that are printed.
const MAX_BUILD_LOG: usize = 4096;
// Types of the OpenCL C interface.
type Handle = *mut c_void;
type Status = c_int;
type Result<T> = std::result::Result<T, String>;
type ContextCallback =
    Option<unsafe extern "system" fn(*const c_char, *const c_void, usize, Handle)>;
type BuildCallback = Option<unsafe extern "system" fn(Handle, Handle)>;

// Loader for Linux. Flag 2 is RTLD_NOW, which resolves every symbol at once.
#[cfg(target_os = "linux")]
mod loader {
    use super::*;
    #[link(name = "dl")]
    unsafe extern "C" {
        fn dlopen(name: *const c_char, flags: c_int) -> Handle;
        fn dlsym(handle: Handle, name: *const c_char) -> Handle;
        fn dlclose(handle: Handle) -> c_int;
    }
    pub const NAME: &str = "libOpenCL.so.1";
    pub unsafe fn open(name: *const c_char) -> Handle {
        unsafe { dlopen(name, 2) }
    }
    pub unsafe fn symbol(handle: Handle, name: *const c_char) -> Handle {
        unsafe { dlsym(handle, name) }
    }
    pub unsafe fn close(handle: Handle) {
        unsafe {
            dlclose(handle);
        }
    }
}

// Loader for Windows. Flag 0x800 searches only the system directory.
#[cfg(target_os = "windows")]
mod loader {
    use super::*;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryExA(name: *const c_char, file: Handle, flags: u32) -> Handle;
        fn GetProcAddress(handle: Handle, name: *const c_char) -> Handle;
        fn FreeLibrary(handle: Handle) -> c_int;
    }
    pub const NAME: &str = "OpenCL.dll";
    pub unsafe fn open(name: *const c_char) -> Handle {
        unsafe { LoadLibraryExA(name, null_mut(), 0x800) }
    }
    pub unsafe fn symbol(handle: Handle, name: *const c_char) -> Handle {
        unsafe { GetProcAddress(handle, name) }
    }
    pub unsafe fn close(handle: Handle) {
        unsafe {
            FreeLibrary(handle);
        }
    }
}

// On other platforms the library is never found, so auto selects the CPU.
#[cfg(not(any(target_os = "linux", target_os = "windows")))]
mod loader {
    use super::*;
    pub const NAME: &str = "";
    pub unsafe fn open(_: *const c_char) -> Handle {
        null_mut()
    }
    pub unsafe fn symbol(_: Handle, _: *const c_char) -> Handle {
        null_mut()
    }
    pub unsafe fn close(_: Handle) {}
}

// Closes the library when the last function that uses it is dropped.
struct Library(Handle);
impl Drop for Library {
    fn drop(&mut self) {
        unsafe { loader::close(self.0) }
    }
}

// Declares a structure with one function pointer per OpenCL call, and a
// loader that fails if any of them is missing.
macro_rules! api {
    ($($name:ident($($arg:ty),*) -> $ret:ty;)+) => {
        #[allow(non_snake_case)]
        struct Api {
            $($name: unsafe extern "system" fn($($arg),*) -> $ret,)+
            _library: Library,
        }
        impl Api {
            #[allow(non_snake_case)]
            fn load(name: &str) -> Result<Self> {
                let name = CString::new(name).map_err(|_| "invalid loader name")?;
                let raw = unsafe { loader::open(name.as_ptr()) };
                if raw.is_null() { return Err("OpenCL loader unavailable".into()); }
                let library = Library(raw);
                $(let $name = unsafe {
                    let ptr = loader::symbol(raw, concat!(stringify!($name), "\0").as_ptr().cast());
                    if ptr.is_null() { return Err(concat!("OpenCL symbol missing: ", stringify!($name)).into()); }
                    // The signature must match the OpenCL 1.2 header exactly.
                    std::mem::transmute::<Handle, unsafe extern "system" fn($($arg),*) -> $ret>(ptr)
                };)+
                Ok(Self { $($name,)+ _library: library })
            }
        }
    };
}
api! {
    clGetPlatformIDs(u32, *mut Handle, *mut u32) -> Status;
    clGetDeviceIDs(Handle, u64, u32, *mut Handle, *mut u32) -> Status;
    clGetDeviceInfo(Handle, u32, usize, Handle, *mut usize) -> Status;
    clCreateContext(*const isize, u32, *const Handle, ContextCallback, Handle, *mut Status) -> Handle;
    clCreateCommandQueue(Handle, Handle, u64, *mut Status) -> Handle;
    clCreateProgramWithSource(Handle, u32, *const *const c_char, *const usize, *mut Status) -> Handle;
    clBuildProgram(Handle, u32, *const Handle, *const c_char, BuildCallback, Handle) -> Status;
    clGetProgramBuildInfo(Handle, Handle, u32, usize, Handle, *mut usize) -> Status;
    clCreateKernel(Handle, *const c_char, *mut Status) -> Handle;
    clCreateBuffer(Handle, u64, usize, Handle, *mut Status) -> Handle;
    clSetKernelArg(Handle, u32, usize, *const c_void) -> Status;
    clEnqueueWriteBuffer(Handle, Handle, u32, usize, usize, *const c_void, u32, *const Handle, *mut Handle) -> Status;
    clEnqueueNDRangeKernel(Handle, Handle, u32, *const usize, *const usize, *const usize, u32, *const Handle, *mut Handle) -> Status;
    clEnqueueReadBuffer(Handle, Handle, u32, usize, usize, Handle, u32, *const Handle, *mut Handle) -> Status;
    clFinish(Handle) -> Status;
    clReleaseMemObject(Handle) -> Status;
    clReleaseKernel(Handle) -> Status;
    clReleaseProgram(Handle) -> Status;
    clReleaseCommandQueue(Handle) -> Status;
    clReleaseContext(Handle) -> Status;
}

// Converts an OpenCL status code into a result.
fn check(status: Status, operation: &str) -> Result<()> {
    if status == 0 {
        Ok(())
    } else {
        Err(format!("{operation} failed ({status})"))
    }
}

// Returns the GPUs of one platform. Type 4 is CL_DEVICE_TYPE_GPU.
fn platform_devices(api: &Api, platform: Handle) -> Result<Vec<Handle>> {
    let mut n = 0;
    let status = unsafe { (api.clGetDeviceIDs)(platform, 4, 0, null_mut(), &mut n) };
    // CL_DEVICE_NOT_FOUND: the platform works but has no GPU.
    if status == -1 {
        return Ok(Vec::new());
    }
    // A failed call may leave the count at zero. Check the status first.
    check(status, "OpenCL devices")?;
    if n == 0 {
        return Ok(Vec::new());
    }
    if n > 1024 {
        return Err("Too many OpenCL devices".into());
    }
    let mut found = vec![null_mut(); n as usize];
    unsafe {
        check(
            (api.clGetDeviceIDs)(platform, 4, n, found.as_mut_ptr(), null_mut()),
            "OpenCL devices",
        )?;
    }
    Ok(found)
}

// A GPU and the platform that enumerated it.
type Device = (Handle, Handle);

// Returns the GPUs of the usable platforms and one error per platform that
// failed. The device indices are not reliable if there is any error.
fn devices(api: &Api) -> Result<(Vec<Device>, Vec<String>)> {
    let mut n = 0;
    unsafe {
        check(
            (api.clGetPlatformIDs)(0, null_mut(), &mut n),
            "OpenCL platforms",
        )?;
    }
    if n == 0 || n > 1024 {
        return Err("No usable OpenCL platforms".into());
    }
    let mut platforms = vec![null_mut(); n as usize];
    unsafe {
        check(
            (api.clGetPlatformIDs)(n, platforms.as_mut_ptr(), null_mut()),
            "OpenCL platforms",
        )?;
    }
    let mut result = Vec::new();
    let mut errors = Vec::new();
    for (index, platform) in platforms.into_iter().enumerate() {
        match platform_devices(api, platform) {
            Ok(found) if result.len() + found.len() > 4096 => {
                return Err("Too many OpenCL devices".into());
            }
            Ok(found) => result.extend(found.into_iter().map(|device| (platform, device))),
            Err(e) => errors.push(format!("platform {index}: {e}")),
        }
    }
    if result.is_empty() {
        errors.push("No OpenCL GPU devices".into());
        return Err(errors.join("; "));
    }
    Ok((result, errors))
}

// Prints the index and the name of each GPU to stderr.
pub fn list() -> Result<()> {
    let api = Api::load(loader::NAME)?;
    let (found, errors) = devices(&api)?;
    for (index, (_, device)) in found.into_iter().enumerate() {
        let mut n = 0;
        unsafe {
            check(
                // 0x102b is CL_DEVICE_NAME. The first call returns its
                // length.
                (api.clGetDeviceInfo)(device, 0x102b, 0, null_mut(), &mut n),
                "OpenCL device name",
            )?;
        }
        if n == 0 || n > 4096 {
            return Err("Invalid OpenCL device name".into());
        }
        let mut name = vec![0; n];
        unsafe {
            check(
                (api.clGetDeviceInfo)(device, 0x102b, n, name.as_mut_ptr().cast(), null_mut()),
                "OpenCL device name",
            )?;
        }
        // Remove control characters, because the driver chooses this text.
        let name: String = String::from_utf8_lossy(&name)
            .chars()
            .filter(|c| !c.is_control())
            .collect();
        eprintln!("{index}: {name}");
    }
    if !errors.is_empty() {
        return Err(format!("Incomplete device list: {}", errors.join("; ")));
    }
    Ok(())
}

// Compiled kernel with its buffers for one device. Null handles have not been
// created yet, so a partial value can also be dropped.
pub struct Gpu {
    api: Api,
    context: Handle,
    queue: Handle,
    program: Handle,
    kernel: Handle,
    input: Handle,
    output: Handle,
}

// The OpenCL handles are used by one search thread at a time. The session
// serializes ownership via a Mutex, and joins the thread before reuse/drop.
unsafe impl Send for Gpu {}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            if !self.queue.is_null() {
                (self.api.clFinish)(self.queue);
            }
            if !self.output.is_null() {
                (self.api.clReleaseMemObject)(self.output);
            }
            if !self.input.is_null() {
                (self.api.clReleaseMemObject)(self.input);
            }
            if !self.kernel.is_null() {
                (self.api.clReleaseKernel)(self.kernel);
            }
            if !self.program.is_null() {
                (self.api.clReleaseProgram)(self.program);
            }
            if !self.queue.is_null() {
                (self.api.clReleaseCommandQueue)(self.queue);
            }
            if !self.context.is_null() {
                (self.api.clReleaseContext)(self.context);
            }
        }
    }
}

impl Gpu {
    // Opens the requested GPU, or the first one that works.
    pub fn select(index: Option<u32>) -> Result<Self> {
        Self::select_from(loader::NAME, index)
    }

    // Same as select, with a replaceable library for the tests.
    fn select_from(loader_name: &str, index: Option<u32>) -> Result<Self> {
        let api = Api::load(loader_name)?;
        let (found, mut errors) = devices(&api)?;
        if let Some(index) = index {
            // The index may identify another device if a platform is missing.
            if !errors.is_empty() {
                return Err(errors.join("; "));
            }
            let device = *found
                .get(index as usize)
                .ok_or("Requested OpenCL GPU device does not exist")?;
            log!(Debug, "Initializing OpenCL device index={index}");
            return Self::open(api, device).map_err(|e| format!("GPU {index}: {e}"));
        }
        // Try compatible devices in enumeration order; no CPU device is
        // ever enumerated as a GPU. Failed initializations release handles.
        for (index, device) in found.into_iter().enumerate() {
            log!(Debug, "Initializing OpenCL device index={index}");
            match Self::open(Api::load(loader_name)?, device) {
                Ok(gpu) => {
                    if !errors.is_empty() {
                        log!(Warn, "OpenCL skipped: {}", errors.join("; "));
                    }
                    return Ok(gpu);
                }
                Err(e) => errors.push(format!("GPU {index}: {e}")),
            }
        }
        Err(errors.join("; "))
    }

    // Creates every object of the device and verifies the kernel before using
    // it.
    fn open(api: Api, (platform, device): Device) -> Result<Self> {
        let mut gpu = Self {
            api,
            context: null_mut(),
            queue: null_mut(),
            program: null_mut(),
            kernel: null_mut(),
            input: null_mut(),
            output: null_mut(),
        };
        let mut status = 0;
        // Without CL_CONTEXT_PLATFORM, the driver chooses the platform.
        // 0x1084 is CL_CONTEXT_PLATFORM. The list ends with zero.
        let properties = [0x1084, platform as isize, 0];
        unsafe {
            gpu.context = (gpu.api.clCreateContext)(
                properties.as_ptr(),
                1,
                &device,
                None,
                null_mut(),
                &mut status,
            );
            check(status, "OpenCL context")?;
            gpu.queue = (gpu.api.clCreateCommandQueue)(gpu.context, device, 0, &mut status);
            check(status, "OpenCL queue")?;
            let source = include_str!("search.cl");
            let ptr = source.as_ptr().cast();
            gpu.program = (gpu.api.clCreateProgramWithSource)(
                gpu.context,
                1,
                &ptr,
                &source.len(),
                &mut status,
            );
            check(status, "OpenCL program")?;
            log!(Debug, "Compiling the OpenCL kernel");
            check(
                (gpu.api.clBuildProgram)(
                    gpu.program,
                    1,
                    &device,
                    c"-cl-std=CL1.2".as_ptr(),
                    None,
                    null_mut(),
                ),
                "OpenCL kernel compilation",
            )
            .map_err(|e| e + &gpu.build_log(device))?;
            gpu.kernel = (gpu.api.clCreateKernel)(gpu.program, c"search".as_ptr(), &mut status);
            check(status, "OpenCL kernel")?;
            // Flags 4 and 2 are CL_MEM_READ_ONLY and CL_MEM_WRITE_ONLY.
            gpu.input = (gpu.api.clCreateBuffer)(gpu.context, 4, 352, null_mut(), &mut status);
            check(status, "OpenCL input buffer")?;
            gpu.output =
                (gpu.api.clCreateBuffer)(gpu.context, 2, BATCH + 64, null_mut(), &mut status);
            check(status, "OpenCL output buffer")?;
            check(
                (gpu.api.clSetKernelArg)(
                    gpu.kernel,
                    0,
                    size_of::<Handle>(),
                    (&gpu.input as *const Handle).cast(),
                ),
                "OpenCL input argument",
            )?;
            check(
                (gpu.api.clSetKernelArg)(
                    gpu.kernel,
                    1,
                    size_of::<Handle>(),
                    (&gpu.output as *const Handle).cast(),
                ),
                "OpenCL output argument",
            )?;
        }
        log!(Debug, "Testing the OpenCL kernel");
        gpu.self_test()?;
        Ok(gpu)
    }

    // Best effort: a missing log must not hide the compilation error.
    fn build_log(&self, device: Handle) -> String {
        let mut n = 0;
        // 0x1183 is CL_PROGRAM_BUILD_LOG.
        let status = unsafe {
            (self.api.clGetProgramBuildInfo)(self.program, device, 0x1183, 0, null_mut(), &mut n)
        };
        if status != 0 || n == 0 || n > 1 << 20 {
            return String::new();
        }
        let mut log = vec![0; n];
        let status = unsafe {
            (self.api.clGetProgramBuildInfo)(
                self.program,
                device,
                0x1183,
                n,
                log.as_mut_ptr().cast(),
                null_mut(),
            )
        };
        if status != 0 {
            return String::new();
        }
        let log: String = String::from_utf8_lossy(&log)
            .chars()
            .map(|c| if c.is_control() { ' ' } else { c })
            .take(MAX_BUILD_LOG)
            .collect();
        match log.trim() {
            "" => String::new(),
            log => format!(": {log}"),
        }
    }

    // Compares the device with the CPU before accepting it.
    fn self_test(&mut self) -> Result<()> {
        // The same synthetic challenge as MINER-PROTOCOL.md, and a
        // nontrivial target across a 64-bit nonce carry boundary.
        let mut raw = [0; CHALLENGE_SIZE];
        for (i, value) in [(0, 1), (8, 7), (80, 100), (88, 110), (2860, 2)] {
            raw[i] = value;
        }
        raw[2861..].fill(255);
        let c = Challenge::new(&raw);
        if self.batch(&c, 0x000102030405060708090a0b0c0d0e0f, 1)? != [1] {
            return Err("OpenCL self-test rejected vector".into());
        }
        raw[2861] = 127;
        let c = Challenge::new(&raw);
        let first = u64::MAX as u128 - 1;
        let flags = self.batch(&c, first, 4)?;
        for (i, flag) in flags.iter().enumerate() {
            if (*flag == 1) != c.qualifies(first + i as u128) {
                return Err("OpenCL self-test mismatch".into());
            }
        }
        Ok(())
    }

    // Tests count consecutive nonces and returns one flag for each of them.
    pub fn batch(&mut self, challenge: &Challenge, start: u128, count: usize) -> Result<Vec<u8>> {
        if count == 0 || count > BATCH || start.checked_add(count as u128 - 1).is_none() {
            return Err("Invalid OpenCL nonce range".into());
        }
        let input = challenge.device_input(start);
        let mut output = vec![0; count + 64];
        // The write and the read are blocking, so the buffers outlive both
        // calls.
        unsafe {
            check(
                (self.api.clEnqueueWriteBuffer)(
                    self.queue,
                    self.input,
                    1,
                    0,
                    input.len(),
                    input.as_ptr().cast(),
                    0,
                    null(),
                    null_mut(),
                ),
                "OpenCL write",
            )?;
            check(
                (self.api.clEnqueueNDRangeKernel)(
                    self.queue,
                    self.kernel,
                    1,
                    null(),
                    &count,
                    null(),
                    0,
                    null(),
                    null_mut(),
                ),
                "OpenCL dispatch",
            )?;
            check(
                (self.api.clEnqueueReadBuffer)(
                    self.queue,
                    self.output,
                    1,
                    0,
                    output.len(),
                    output.as_mut_ptr().cast(),
                    0,
                    null(),
                    null_mut(),
                ),
                "OpenCL read",
            )?;
        }
        // Check the first nonce of every batch against the CPU, and reject
        // invalid flags.
        if output[count..] != challenge.digest(start)
            || (output[0] == 1) != challenge.qualifies(start)
            || output[..count].iter().any(|x| *x > 1)
        {
            return Err("OpenCL digest or result mismatch".into());
        }
        output.truncate(count);
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Backend, Preferences};
    use std::sync::{Arc, Mutex, atomic::Ordering};
    use std::time::{Duration, Instant};

    #[cfg(target_os = "linux")]
    #[test]
    fn simulated_opencl_abi_and_kernel() {
        // The simulation executes the actual .cl source as scalar C. It
        // checks host ABI/buffers and arithmetic, not a GPU compiler/driver.
        let base = std::env::temp_dir().join(format!("galben-opencl-{}", std::process::id()));
        std::fs::create_dir_all(&base).unwrap();
        let library = base.join("libgalben-opencl-sim.so");
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let status = std::process::Command::new("cc")
            .args(["-shared", "-fPIC", "-std=c11", "-O2"])
            .arg(root.join("tests/opencl_sim.c"))
            .arg("-o")
            .arg(&library)
            .status()
            .unwrap();
        assert!(status.success());
        let name = library.to_str().unwrap();
        assert!(Gpu::select_from(name, Some(2)).is_err());
        assert!(Gpu::select_from(name, Some(1)).is_err());
        let mut gpu = Gpu::select_from(name, None).unwrap();
        let mut raw = std::array::from_fn(|i| (i % 251) as u8);
        raw[2861] = 127;
        let challenge = Challenge::new(&raw);
        for (start, n) in [(0, 32), (u64::MAX as u128 - 4, 16), (u128::MAX - 3, 4)] {
            let flags = gpu.batch(&challenge, start, n).unwrap();
            for (i, flag) in flags.into_iter().enumerate() {
                assert_eq!(flag == 1, challenge.qualifies(start + i as u128));
            }
        }
        for nonce in [0, u64::MAX as u128, u128::MAX] {
            for (challenge, expected) in crate::pow::tests::boundary(&raw, nonce) {
                assert_eq!(gpu.batch(&challenge, nonce, 1).unwrap(), [expected as u8]);
            }
        }
        assert!(gpu.batch(&challenge, u128::MAX, 2).is_err());
        drop(gpu);
        let backend = Backend::select_with(
            Preferences {
                backend: "gpu".into(),
                threads: 2,
                device: Some(0),
                level: crate::logging::Level::Warn,
            },
            |i| Gpu::select_from(name, i),
        )
        .unwrap();
        assert_eq!(backend.capability(), 2);
        let mut search = backend.start(1, &[0; CHALLENGE_SIZE]).unwrap();
        let at = Instant::now();
        while search.hashes.load(Ordering::Relaxed) == 0 {
            assert!(at.elapsed() < Duration::from_secs(5));
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(search.stop());
        assert!(search.winner.lock().unwrap().is_none());
        raw[2861..].fill(255);
        let mut search = backend.start(2, &raw).unwrap();
        let at = Instant::now();
        let nonce = loop {
            if let Some(nonce) = *search.winner.lock().unwrap() {
                break nonce;
            }
            assert!(at.elapsed() < Duration::from_secs(5));
            std::thread::sleep(Duration::from_millis(5));
        };
        assert!(search.stop());
        assert!(Challenge::new(&raw).qualifies(nonce));
        drop(backend);
        std::fs::remove_dir_all(base).unwrap();
    }

    #[test]
    #[ignore = "requires a physical OpenCL GPU and driver"]
    fn real_opencl_device() {
        let index = std::env::var("GALBEN_TEST_OPENCL_DEVICE")
            .ok()
            .map(|s| s.parse().unwrap());
        let mut gpu = Gpu::select(index).expect("physical OpenCL GPU required");
        let mut raw = [0; CHALLENGE_SIZE];
        raw[2861] = 127;
        let challenge = Challenge::new(&raw);
        let flags = gpu.batch(&challenge, u64::MAX as u128 - 7, 32).unwrap();
        for (i, flag) in flags.into_iter().enumerate() {
            assert_eq!(
                flag == 1,
                challenge.qualifies(u64::MAX as u128 - 7 + i as u128)
            );
        }
        let backend = Backend::Gpu(Arc::new(Mutex::new(gpu)));
        let mut search = backend.start(1, &[0; CHALLENGE_SIZE]).unwrap();
        let at = Instant::now();
        while search.hashes.load(Ordering::Relaxed) == 0 {
            assert!(at.elapsed() < Duration::from_secs(5));
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(search.stop());
        assert!(search.winner.lock().unwrap().is_none());
    }
}
