//! The Decisions page's moving pictures (decide::loop_frames): a box's own frames, played in real time and round
//! again, drawn straight into a Qt item's texture (app/src/loopitem.cpp, `mm_app_render_loop`).
//!
//! **Why not pictures:** until 2026-12-07 each frame of a loop was its own picture from the project's server
//! (`/api/frames/NNNNN.jpg?x=..`): a 4K frame decoded (57-82 ms when it wasn't next in line), its colour converted
//! (6 ms release, 19-22 ms debug), cut out, scaled and sent as a JPEG; a card asked for every frame of its loops at
//! once, so the decoders jumped about the video, and the boxes (drawn from data) ran ahead of the picture under them,
//! which kept showing the last frame that had arrived (the user's 4K party clip).
//!
//! **Now:** each loop has its own decoder that reads its span forward once, from the first frame to the last (one
//! seek), keeping each frame it plays cut out and scaled to the item's size (RGBA, a few MB a loop). The item shows
//! frame `index` of the loop and tells the page which one ([`Loop::draw`]), so the boxes over it are the ones for
//! the frame on screen. Until a frame is ready, the one before it stays (the loop waits, it never skips ahead of the
//! picture). Frames are in the detect colour, as the scan saw them (as the pictures were), and only the part shown
//! is converted (mm_media::convert::detect_rect): converting the whole 4K frame took 60 ms of the ~65 ms a frame
//! cost on the 4K party clip while the app was busy (dev build); the part alone, ~2 ms.
//!
//! A loop not drawn for LOOP_IDLE is dropped, and its decoder stops.
use anyhow::{anyhow, Result};
use mm_vision::Mat;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub const LOOP_IDLE: Duration = Duration::from_secs(20);

/// One loop: the clip, and per frame played its slot and the rectangle of that frame shown (x, y, w, h, frame px).
pub struct Loop {
    video: String,
    frames: Vec<(usize, [f64; 4])>,
    fps: f64,
    st: Mutex<St>,
    stop: AtomicBool,
}

struct St {
    /// the size the frames are made at, and a number bumped when it changes (older work is dropped)
    size: (u32, u32),
    gen: u64,
    pics: Vec<Option<Arc<Vec<u8>>>>,
    /// where playing started (frame 0) and the frame shown last
    t0: Option<Instant>,
    shown: Option<usize>,
    used: Instant,
    error: String,
}

#[derive(Default)]
pub struct Loops {
    map: Mutex<HashMap<String, Arc<Loop>>>,
    next: AtomicU64,
}

impl Loops {
    /// A loop of `frames` [(slot, [x, y, w, h])] of `video`, played at `fps` frames a second -> its key. The same
    /// frames of the same clip give the loop already made.
    pub fn add(&self, video: &str, frames: Vec<(usize, [f64; 4])>, fps: f64) -> String {
        let mut m = self.map.lock().unwrap();
        let now = Instant::now();
        m.retain(|_, l| {
            let keep = now.duration_since(l.st.lock().unwrap().used) < LOOP_IDLE;
            if !keep {
                l.stop.store(true, Relaxed);
            }
            keep
        });
        if let Some((k, _)) = m.iter().find(|(_, l)| l.video == video && l.frames == frames) {
            return k.clone();
        }
        let k = format!("loop{}", self.next.fetch_add(1, Relaxed));
        let n = frames.len();
        m.insert(k.clone(), Arc::new(Loop {
            video: video.to_string(),
            frames,
            fps: fps.max(1.0),
            st: Mutex::new(St { size: (0, 0), gen: 0, pics: vec![None; n], t0: None, shown: None, used: now, error: String::new() }),
            stop: AtomicBool::new(false),
        }));
        k
    }

    pub fn get(&self, key: &str) -> Option<Arc<Loop>> {
        self.map.lock().unwrap().get(key).cloned()
    }

    /// Stop every loop (another project opens).
    pub fn clear(&self) {
        for (_, l) in self.map.lock().unwrap().drain() {
            l.stop.store(true, Relaxed);
        }
    }
}

impl Loop {
    /// The picture to show now at (w, h), and its frame number in the loop: frame `hold` if it's >= 0 (the pointer
    /// scrubbing), else the one the clock is at. None until the first frame is made. Starts the decoder when the
    /// size is new.
    pub fn frame(self: &Arc<Loop>, w: u32, h: u32, hold: i32) -> Result<Option<(usize, Arc<Vec<u8>>)>> {
        let mut st = self.st.lock().unwrap();
        st.used = Instant::now();
        if !st.error.is_empty() {
            return Err(anyhow!("{}", st.error));
        }
        if st.size != (w, h) {
            st.size = (w, h);
            st.gen += 1;
            st.pics = vec![None; self.frames.len()];
            st.t0 = None;
            st.shown = None;
            let (me, gen) = (self.clone(), st.gen);
            std::thread::Builder::new().name("loop".into()).spawn(move || {
                if let Err(e) = me.decode(gen, w, h) {
                    me.st.lock().unwrap().error = format!("{e:#}");
                }
            })?;
        }
        let n = self.frames.len();
        let want = if hold >= 0 {
            (hold as usize).min(n - 1)
        } else {
            let now = Instant::now();
            let t0 = *st.t0.get_or_insert(now);
            let i = (now.duration_since(t0).as_secs_f64() * self.fps) as usize;
            if st.pics.iter().all(Option::is_some) {
                i % n
            } else if i < n && st.pics[i].is_some() {
                i
            } else {
                // not made yet: hold the last frame, and the clock with it
                let last = st.shown.unwrap_or(0);
                if st.pics[last].is_some() {
                    st.t0 = Some(now - Duration::from_secs_f64(last as f64 / self.fps));
                }
                last
            }
        };
        let at = if st.pics[want].is_some() { Some(want) } else { st.shown.filter(|s| st.pics[*s].is_some()) };
        Ok(at.map(|a| {
            st.shown = Some(a);
            (a, st.pics[a].clone().unwrap())
        }))
    }

    /// Read the loop's span forward once, keeping its frames cut out and scaled to (w, h), RGBA.
    fn decode(&self, gen: u64, w: u32, h: u32) -> Result<()> {
        let (Some(first), Some(last)) = (self.frames.first().map(|f| f.0), self.frames.last().map(|f| f.0)) else { return Ok(()) };
        mm_media::decode::init();
        let mut d = mm_media::Decoder::open(&self.video)?;
        let tags = d.colour_tags().map(|s| s.to_string());
        let t_start = Instant::now();
        let (mut conv, mut cutms, mut decms) = (0f64, 0f64, 0f64);
        let mut f = d.frame_at(first)?.ok_or_else(|| anyhow!("no frame {first}"))?;
        decms += t_start.elapsed().as_secs_f64();
        let mut t = first;
        let mut i = 0;
        loop {
            while i < self.frames.len() && self.frames[i].0 == t {
                if self.stop.load(Relaxed) || self.st.lock().unwrap().gen != gen {
                    return Ok(());
                }
                let t1 = Instant::now();
                // only the part shown: a 4K frame's whole conversion was most of a loop's cost
                let r = self.frames[i].1;
                let (img, at) = mm_media::convert::detect_rect(&f, &d.probe, tags.as_deref(), [r[0], r[1], r[0] + r[2], r[1] + r[3]])?;
                let m = Mat::from_vec(img.h as usize, img.w as usize, 3, img.data);
                conv += t1.elapsed().as_secs_f64();
                let t1 = Instant::now();
                let pic = Arc::new(cut_rgba(&m, [r[0] - at[0], r[1] - at[1], r[2], r[3]], w, h));
                cutms += t1.elapsed().as_secs_f64();
                let mut st = self.st.lock().unwrap();
                if st.gen != gen {
                    return Ok(());
                }
                st.pics[i] = Some(pic);
                i += 1;
            }
            if i >= self.frames.len() || t >= last {
                crate::log::info(&format!("loop: {} frames ({}..{}) at {w}x{h} in {:.0} ms: decode {:.0}, colour {:.0}, cut {:.0}",
                    self.frames.len(), first, last, t_start.elapsed().as_secs_f64() * 1e3, decms * 1e3, conv * 1e3, cutms * 1e3));
                return Ok(());
            }
            let t1 = Instant::now();
            let next = d.next()?;
            decms += t1.elapsed().as_secs_f64();
            match next {
                Some((u, g)) => {
                    t = u;
                    f = g;
                }
                None => return Ok(()),
            }
        }
    }
}

/// The rectangle r = [x, y, w, h] (frame pixels, may reach past the frame: black there) of BGR picture m, scaled to
/// (ow, oh), as RGBA (opaque).
pub fn cut_rgba(m: &Mat<u8>, r: [f64; 4], ow: u32, oh: u32) -> Vec<u8> {
    let (ow, oh) = (ow.max(1) as usize, oh.max(1) as usize);
    // cut whole pixels (rounded outwards), then scale by area
    let (x0, y0) = (r[0].floor() as i64, r[1].floor() as i64);
    let (cw, ch) = (((r[0] + r[2]).ceil() as i64 - x0).max(1) as usize, ((r[1] + r[3]).ceil() as i64 - y0).max(1) as usize);
    let mut c = Mat::<u8>::new(ch, cw, 3);
    let (sx0, sx1) = (x0.clamp(0, m.cols as i64), (x0 + cw as i64).clamp(0, m.cols as i64));
    if sx1 > sx0 {
        let n = (sx1 - sx0) as usize * 3;
        for row in 0..ch as i64 {
            let sy = y0 + row;
            if (0..m.rows as i64).contains(&sy) {
                let (s, d) = ((sy as usize * m.cols + sx0 as usize) * 3, (row as usize * cw + (sx0 - x0) as usize) * 3);
                c.data[d..d + n].copy_from_slice(&m.data[s..s + n]);
            }
        }
    }
    let interp = if ow < cw { mm_vision::Interp::Area } else { mm_vision::Interp::Linear };
    let s = if (ow, oh) == (cw, ch) { c } else { mm_vision::resize_u8(&c, ow, oh, 0.0, 0.0, interp) };
    let mut out = vec![255u8; ow * oh * 4];
    for (p, q) in s.data.chunks_exact(3).zip(out.chunks_exact_mut(4)) {
        q[0] = p[2];
        q[1] = p[1];
        q[2] = p[0];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cut_is_rgba_black_outside() {
        let mut m = Mat::<u8>::new(4, 6, 3);
        for (i, v) in m.data.chunks_exact_mut(3).enumerate() {
            v.copy_from_slice(&[i as u8, 100, 200]); // B G R
        }
        let c = cut_rgba(&m, [-1.0, 2.0, 3.0, 3.0], 3, 3);
        assert_eq!(&c[0..4], &[0, 0, 0, 255]); // outside the frame
        assert_eq!(&c[4..8], &[200, 100, 12, 255]); // pixel (0, 2): RGBA
        assert_eq!(c.len(), 3 * 3 * 4);
    }
}
