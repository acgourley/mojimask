//! The C ABI (include/mm_app.h). Thin: JSON in and out, so new commands and state never change it.
//! Panics are caught at the boundary and returned as errors.
use crate::render::{draw, GpuState, RenderInfo};
use crate::{log, App, Config};
use serde_json::{json, Value};
use std::ffi::{c_char, c_void, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};

pub type MmNotifyFn = Option<extern "C" fn(*mut c_void, *const c_char)>;
pub type MmLogFn = Option<extern "C" fn(*mut c_void, i32, *const c_char)>;

#[derive(Clone, Copy)]
struct Ctx(usize);

fn cstr(p: *const c_char) -> String {
    if p.is_null() {
        return String::new();
    }
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}

fn out(s: String) -> *mut c_char {
    CString::new(s.replace('\0', "")).unwrap().into_raw()
}

fn write_err(s: &str, buf: *mut c_char, len: i32) {
    if buf.is_null() || len <= 0 {
        return;
    }
    let n = s.len().min(len as usize - 1);
    unsafe {
        std::ptr::copy_nonoverlapping(s.as_ptr(), buf as *mut u8, n);
        *buf.add(n) = 0;
    }
}

#[no_mangle]
pub extern "C" fn mm_app_abi() -> u32 {
    2
}

#[no_mangle]
pub extern "C" fn mm_app_new(config: *const c_char, notify: MmNotifyFn, logf: MmLogFn, ctx: *mut c_void) -> *mut App {
    let c = Ctx(ctx as usize);
    if let Some(f) = logf {
        log::set_sink(Some(Box::new(move |lv, m| {
            let s = CString::new(m.replace('\0', "")).unwrap();
            f(c.0 as *mut c_void, lv, s.as_ptr());
        })));
    }
    let cfg: Config = serde_json::from_str(&cstr(config)).unwrap_or_else(|e| {
        log::error(&format!("mm_app_new: bad config ({e}); using defaults"));
        Config::default()
    });
    let n: crate::NotifyFn = match notify {
        Some(f) => Box::new(move |paths| {
            let s = CString::new(paths).unwrap();
            f(c.0 as *mut c_void, s.as_ptr());
        }),
        None => Box::new(|_| {}),
    };
    match catch_unwind(AssertUnwindSafe(|| App::new(cfg, n))) {
        Ok(a) => Box::into_raw(Box::new(a)),
        Err(_) => std::ptr::null_mut(),
    }
}

/// # Safety
/// `app` must come from `mm_app_new` and not be used after.
#[no_mangle]
pub unsafe extern "C" fn mm_app_free(app: *mut App) {
    if !app.is_null() {
        drop(Box::from_raw(app));
    }
    log::set_sink(None);
}

/// # Safety
/// `app` must be live.
#[no_mangle]
pub unsafe extern "C" fn mm_app_state(app: *mut App, path: *const c_char) -> *mut c_char {
    let a = &*app;
    let p = cstr(path);
    match catch_unwind(AssertUnwindSafe(|| a.state(&p))) {
        Ok(v) => out(v.to_string()),
        Err(_) => out("null".into()),
    }
}

/// # Safety
/// `app` must be live.
#[no_mangle]
pub unsafe extern "C" fn mm_app_call(app: *mut App, cmd: *const c_char, args: *const c_char) -> *mut c_char {
    let a = &*app;
    let (cmd, args) = (cstr(cmd), cstr(args));
    let r = catch_unwind(AssertUnwindSafe(|| {
        let v: Value = if args.trim().is_empty() { json!({}) } else { serde_json::from_str(&args)? };
        a.call(&cmd, &v)
    }));
    let v = match r {
        Ok(Ok(v)) => json!({"ok": true, "result": v}),
        Ok(Err(e)) => json!({"ok": false, "error": format!("{e:#}")}),
        Err(_) => json!({"ok": false, "error": format!("{cmd}: panicked")}),
    };
    out(v.to_string())
}

/// # Safety
/// `s` must come from this library.
#[no_mangle]
pub unsafe extern "C" fn mm_app_string_free(s: *mut c_char) {
    if !s.is_null() {
        drop(CString::from_raw(s));
    }
}

/// # Safety
/// Host render thread; `device`, `queue`, `texture` live Metal objects (see mm_app.h).
#[no_mangle]
pub unsafe extern "C" fn mm_app_render(app: *mut App, device: *mut c_void, queue: *mut c_void, texture: *mut c_void,
                                       res: *mut RenderInfo, err: *mut c_char, errlen: i32) -> i32 {
    let a = &*app;
    let r = catch_unwind(AssertUnwindSafe(|| render_host(a, device, queue, texture)));
    match r {
        Ok(Ok(x)) => {
            if !res.is_null() {
                *res = x;
            }
            0
        }
        Ok(Err(e)) => {
            write_err(&format!("{e:#}"), err, errlen);
            -1
        }
        Err(_) => {
            write_err("render panicked", err, errlen);
            -1
        }
    }
}

/// # Safety
/// `app` must be live, `key` a C string; call on the render thread.
/// Draw loop `key` (loops.rs) into the host's texture (RGBA8, the item's size): frame `hold` of it if >= 0, else the
/// one its clock is at. Returns the loop's frame now shown, -1 when none is ready yet, -2 on an error (in err).
#[no_mangle]
pub unsafe extern "C" fn mm_app_render_loop(app: *mut App, key: *const c_char, device: *mut c_void, queue: *mut c_void,
                                            texture: *mut c_void, hold: i32, err: *mut c_char, errlen: i32) -> i32 {
    let a = &*app;
    let key = CStr::from_ptr(key).to_string_lossy().into_owned();
    match catch_unwind(AssertUnwindSafe(|| render_loop(a, &key, device, queue, texture, hold))) {
        Ok(Ok(i)) => i,
        Ok(Err(e)) => {
            write_err(&format!("{e:#}"), err, errlen);
            -2
        }
        Err(_) => {
            write_err("loop render panicked", err, errlen);
            -2
        }
    }
}

#[cfg(target_os = "macos")]
unsafe fn render_loop(a: &App, key: &str, device: *mut c_void, queue: *mut c_void, texture: *mut c_void, hold: i32) -> anyhow::Result<i32> {
    let Some(lp) = a.sh.loops.get(key) else { return Ok(-1) };
    let mut gl = adopt(a, device, queue)?;
    let g = gl.as_mut().unwrap();
    let now = std::time::Instant::now();
    g.loop_targets.retain(|_, v| now.duration_since(v.1).as_secs_f64() < 2.0);
    let ptr = texture as usize;
    if !g.loop_targets.contains_key(&ptr) {
        let (t, _) = mm_render::device::metal::wrap_texture(&g.gpu.device, texture)?;
        g.loop_targets.insert(ptr, (t, now, (String::new(), usize::MAX)));
    }
    let (w, h) = {
        let e = g.loop_targets.get_mut(&ptr).unwrap();
        e.1 = now;
        (e.0.width(), e.0.height())
    };
    let Some((i, pic)) = lp.frame(w, h, hold)? else { return Ok(-1) };
    let e = g.loop_targets.get_mut(&ptr).unwrap();
    // drawn into the host's texture again every frame: Qt may hand back a texture it has cleared
    g.gpu.queue.write_texture(
        e.0.as_image_copy(),
        &pic,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: Some(h) },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    e.2 = (key.to_string(), i);
    g.gpu.queue.submit([]);
    Ok(i as i32)
}

#[cfg(not(target_os = "macos"))]
unsafe fn render_loop(_: &App, _: &str, _: *mut c_void, _: *mut c_void, _: *mut c_void, _: i32) -> anyhow::Result<i32> {
    anyhow::bail!("mm_app_render_loop: only Metal hosts so far")
}

/// The GPU state on the host's device and queue (made on the first draw, and again for a new window's queue).
#[cfg(target_os = "macos")]
unsafe fn adopt<'a>(a: &'a App, device: *mut c_void, queue: *mut c_void) -> anyhow::Result<std::sync::MutexGuard<'a, Option<GpuState>>> {
    let mut gl = a.sh.gpu.lock().unwrap();
    if gl.as_ref().is_some_and(|g| g.host_queue != queue as usize) {
        *gl = None;
    }
    if gl.is_none() {
        let ad = mm_render::device::metal::adopt(device, queue)?;
        log::info(&format!("render: {}", ad.report));
        *gl = Some(GpuState::new(ad.gpu, queue as usize, ad.report)?);
        // a new window (a QML reload): ask for the frame again, the decoder hands over the one it has
        let t = a.sh.st.lock().unwrap().editor.t;
        crate::commands::request(&a.sh, t);
    }
    Ok(gl)
}

#[cfg(target_os = "macos")]
unsafe fn render_host(a: &App, device: *mut c_void, queue: *mut c_void, texture: *mut c_void) -> anyhow::Result<RenderInfo> {
    let mut gl = adopt(a, device, queue)?;
    let g = gl.as_mut().unwrap();
    let key = texture as usize;
    let tex = if g_target_is(g, key) { None } else { Some(mm_render::device::metal::wrap_texture(&g.gpu.device, texture)?) };
    draw(&a.sh, g, key, tex)
}

#[cfg(target_os = "macos")]
fn g_target_is(g: &GpuState, key: usize) -> bool {
    g.target_key() == Some(key)
}

#[cfg(not(target_os = "macos"))]
unsafe fn render_host(_: &App, _: *mut c_void, _: *mut c_void, _: *mut c_void) -> anyhow::Result<RenderInfo> {
    anyhow::bail!("mm_app_render: only Metal hosts so far")
}

/// # Safety
/// `app` must be live; call on the render thread.
#[no_mangle]
pub unsafe extern "C" fn mm_app_release_gpu(app: *mut App) {
    let a = &*app;
    *a.sh.gpu.lock().unwrap() = None;
}
