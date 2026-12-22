//! Keep the weights wired between requests.
//!
//! macOS releases GPU memory about a second after the last command. The next
//! pass then waits about 200 ms while the driver wires the model again. A
//! residency set with a periodic request prevents that during a conversation.
//! The memory becomes reclaimable once the engine has been idle for a while.
use metal::{foreign_types::ForeignType, Buffer, CommandQueue, Device};
use objc::{class, msg_send, runtime::Object, sel, sel_impl};
use std::{
    sync::{
        mpsc::{channel, RecvTimeoutError, Sender},
        Arc,
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};

const PERIOD: Duration = Duration::from_millis(500);
const IDLE_LIMIT: Duration = Duration::from_secs(180);

struct Set(*mut Object);
// MTLResidencySet permits requests from any thread.
unsafe impl Send for Set {}
unsafe impl Sync for Set {}
impl Drop for Set {
    fn drop(&mut self) {
        unsafe {
            let () = msg_send![self.0, endResidency];
            let () = msg_send![self.0, release];
        }
    }
}

pub struct Residency {
    set: Arc<Set>,
    used: Option<Sender<()>>,
    worker: Option<JoinHandle<()>>,
}

impl Residency {
    /// Returns None before macOS 15, which lacks residency sets.
    pub fn new(device: &Device, queue: &CommandQueue, buffers: &[Buffer]) -> Option<Self> {
        let set = unsafe {
            let supported: bool = msg_send![device.as_ptr(), respondsToSelector: sel!(newResidencySetWithDescriptor:error:)];
            if !supported {
                return None;
            }
            let descriptor: *mut Object = msg_send![class!(MTLResidencySetDescriptor), new];
            let mut error: *mut Object = std::ptr::null_mut();
            let set: *mut Object = msg_send![device.as_ptr(), newResidencySetWithDescriptor: descriptor error: &mut error];
            let () = msg_send![descriptor, release];
            if set.is_null() {
                return None;
            }
            for buffer in buffers {
                let () = msg_send![set, addAllocation: buffer.as_ptr()];
            }
            let () = msg_send![set, commit];
            let () = msg_send![set, requestResidency];
            let () = msg_send![queue.as_ptr(), addResidencySet: set];
            Arc::new(Set(set))
        };
        let (used, events) = channel();
        let shared = set.clone();
        let worker = std::thread::spawn(move || {
            // Block without a timer while idle. Each use restarts the clock.
            while events.recv().is_ok() {
                let mut last = Instant::now();
                while last.elapsed() < IDLE_LIMIT {
                    let () = unsafe { msg_send![shared.0, requestResidency] };
                    match events.recv_timeout(PERIOD) {
                        Ok(()) => last = Instant::now(),
                        Err(RecvTimeoutError::Timeout) => {}
                        Err(RecvTimeoutError::Disconnected) => return,
                    }
                }
            }
        });
        Some(Self {
            set,
            used: Some(used),
            worker: Some(worker),
        })
    }

    /// Restart the idle clock. Call once per request, not per pass.
    pub fn touch(&self) {
        let _ = self.used.as_ref().map(|used| used.send(()));
        let () = unsafe { msg_send![self.set.0, requestResidency] };
    }
}

impl Drop for Residency {
    fn drop(&mut self) {
        self.used.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}
