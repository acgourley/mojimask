//! "Whose face is this?": review_server.your_box_questions, in Rust.
//!
//! A box you make (a mask you draw, a part you split off) is a person of its own until you say whose face it is: one
//! question per box, with every person as an answer (and "someone new"), best match first. Best = looks most alike:
//! faces (SFace on near-frontal views, as the scan compares them) and bodies (OSNet on the person's own skeleton box:
//! a whip-pan blur defeats the face but rarely the clothes); then nearest in time and place as the tiebreak. Worked out
//! from the edits every time; the answer is a fact (same: your box + that person). A split-off part isn't offered the
//! person it was split from; people you said it isn't aren't offered either. (party_clip_c: P2's mask at 186-212 was
//! P1, last seen at frame 21 -- six seconds off, never asked.)
//!
//! The looks come from mm-analysis (faces::face, appearance::reid_embed) on the default plan: their last bits can
//! differ from the Python server's (CoreML), so two near-equal candidates can swap places.
//!
//! **Looks are worked out together and kept** ([`Looks`]). Each is up to LOOK_SAMPLES frames of a box; until
//! 2026-12-07 each was read by itself (a seek per frame) and kept in memory by person id, so the first list after
//! opening the user's 4K party clip worked out 73 looks in 35 s (24 s of it reading ~580 frames out of order, 7 s
//! faces, 4 s bodies; dev build), with the app's work (every answer clicked) waiting behind it, after every launch.
//! Now the missing ones are worked out in one pass over their frames in time order (the decoders go forward), and
//! kept in PROJECT/LOOKS_FILE by what they are made of (the frames and boxes), so a person renumbered by a join, or
//! the project opened again, finds them.
use super::project::{people_of, piece_kind, Proj};
use super::Server;
use anyhow::Result;
use mm_core::pyjson::{py_round, Dict, Py};
use mm_records::resolve as R;
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::Mutex;

pub const YOURS_FRAMES_PER_HEAD: f64 = 30.0;
pub const LOOK_SAMPLES: usize = 8;

/// (face, body) of a box: mean unit embeddings, each None when there's nothing to compare.
pub type Look = (Option<Vec<f32>>, Option<Vec<f32>>);

pub const LOOKS_FILE: &str = "looks.json";
/// raised when a look is made differently (the file's looks are then dropped)
const LOOKS_VERSION: i64 = 1;

/// The looks worked out, by what they're made of ([`sample_key`]), kept in PROJECT/LOOKS_FILE.
#[derive(Default)]
pub struct Looks {
    map: Mutex<HashMap<String, Look>>,
    file: Option<std::path::PathBuf>,
    made: std::sync::atomic::AtomicUsize,
}

impl Looks {
    pub fn open(work: &std::path::Path) -> Looks {
        let file = work.join(LOOKS_FILE);
        let mut map = HashMap::new();
        if let Ok(v) = std::fs::read(&file).map_err(anyhow::Error::from).and_then(|b| Ok(serde_json::from_slice::<serde_json::Value>(&b)?)) {
            if v["version"].as_i64() == Some(LOOKS_VERSION) {
                let vec = |x: &serde_json::Value| x.as_array().map(|a| a.iter().map(|f| f.as_f64().unwrap_or(0.0) as f32).collect::<Vec<f32>>());
                for (k, l) in v["looks"].as_object().into_iter().flatten() {
                    map.insert(k.clone(), (vec(&l[0]), vec(&l[1])));
                }
            }
        }
        Looks { map: Mutex::new(map), file: Some(file), made: Default::default() }
    }

    /// how many looks were worked out (not found) since the project opened
    pub fn made(&self) -> usize {
        self.made.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn save(&self) {
        let Some(f) = &self.file else { return };
        let looks: serde_json::Map<String, serde_json::Value> =
            self.map.lock().unwrap().iter().map(|(k, l)| (k.clone(), serde_json::json!([l.0, l.1]))).collect();
        let tmp = f.with_extension("json.tmp");
        let body = serde_json::json!({"version": LOOKS_VERSION, "looks": looks});
        if std::fs::write(&tmp, body.to_string()).and_then(|_| std::fs::rename(&tmp, f)).is_err() {
            let _ = std::fs::remove_file(&tmp); // only a cache: worked out again next time
        }
    }
}

/// The frames and boxes a look of `boxes` is made of: up to LOOK_SAMPLES of its frames, spread out.
fn samples(boxes: &OMap) -> Vec<(i64, [f64; 3])> {
    let mut ts: Vec<i64> = boxes.keys.clone();
    ts.sort();
    let step = (ts.len() / LOOK_SAMPLES).max(1);
    ts.iter().step_by(step).take(LOOK_SAMPLES).map(|t| (*t, boxes.v[t])).collect()
}

fn sample_key(s: &[(i64, [f64; 3])]) -> String {
    s.iter().map(|(t, c)| format!("{t}:{:.2},{:.2},{:.2}", c[0], c[1], c[2])).collect::<Vec<_>>().join(";")
}

/// Work out the looks of `wanted` (samples) not kept yet: their frames read once each, in time order, on as many
/// threads as the project has decoders (each goes forward).
fn make_looks(srv: &Server, p: &Proj, wanted: &[Vec<(i64, [f64; 3])>]) {
    let mut todo: Vec<(String, &Vec<(i64, [f64; 3])>)> = vec![];
    {
        let m = p.looks.map.lock().unwrap();
        for w in wanted {
            let k = sample_key(w);
            if !m.contains_key(&k) && !todo.iter().any(|(x, _)| *x == k) {
                todo.push((k, w));
            }
        }
    }
    if todo.is_empty() {
        return;
    }
    let mut by_t: std::collections::BTreeMap<i64, Vec<(usize, [f64; 3])>> = Default::default();
    for (i, (_, w)) in todo.iter().enumerate() {
        for (t, c) in w.iter() {
            by_t.entry(*t).or_default().push((i, *c));
        }
    }
    let frames: Vec<(i64, Vec<(usize, [f64; 3])>)> = by_t.into_iter().collect();
    let models = srv.models();
    type Got = (usize, i64, Option<Vec<f32>>, Option<mm_vision::Mat<u8>>);
    let threads = 2usize.min(frames.len()).max(1);
    let per = frames.len().div_ceil(threads);
    let got: Vec<Got> = std::thread::scope(|sc| {
        let hs: Vec<_> = frames
            .chunks(per)
            .map(|chunk| {
                let models = &models;
                sc.spawn(move || {
                    let mut out: Vec<Got> = vec![];
                    for (t, boxes) in chunk {
                        let Ok(img) = p.frames.try_get(*t) else { continue };
                        for (i, c) in boxes {
                            let face = crate::evidence::face(models, &img, c).and_then(|f| f.emb);
                            let sk = if !p.poses.is_empty() && (*t as usize) < p.poses.len() {
                                mm_analysis::pose_util::pose_for_head(&p.poses[*t as usize], c, 0.25)
                            } else {
                                None
                            };
                            let bb = mm_analysis::appearance::body_box(c, sk);
                            let crop = mm_analysis::appearance::crop(&img, &bb, 0.0).filter(|cr| cr.rows.min(cr.cols) >= 16);
                            out.push((*i, *t, face, crop));
                        }
                    }
                    out
                })
            })
            .collect();
        hs.into_iter().flat_map(|h| h.join().unwrap_or_default()).collect()
    });
    let mut per_look: Vec<Vec<Got>> = (0..todo.len()).map(|_| vec![]).collect();
    for g in got {
        per_look[g.0].push(g);
    }
    let mut made = vec![];
    for (i, mut g) in per_look.into_iter().enumerate() {
        g.sort_by_key(|x| x.1); // in time order, as each look was read before
        let fs: Vec<Vec<f32>> = g.iter().filter_map(|x| x.2.clone()).collect();
        let crops: Vec<mm_vision::Mat<u8>> = g.into_iter().filter_map(|x| x.3).collect();
        let face = (!fs.is_empty()).then(|| unit(&mm_core::np::mean_rows_f32(&fs.iter().map(|v| v.as_slice()).collect::<Vec<_>>())));
        let body = (!crops.is_empty()).then(|| {
            let e = mm_analysis::appearance::reid_embed(&models, &crops);
            unit(&mm_core::np::mean_rows_f32(&e.iter().map(|v| v.as_slice()).collect::<Vec<_>>()))
        });
        made.push((todo[i].0.clone(), (face, body)));
    }
    p.looks.made.fetch_add(made.len(), std::sync::atomic::Ordering::Relaxed);
    p.looks.map.lock().unwrap().extend(made);
    p.looks.save();
}

/// An insertion-ordered {t: c} (Python's dict).
#[derive(Default, Clone)]
struct OMap {
    keys: Vec<i64>,
    v: HashMap<i64, [f64; 3]>,
}

impl OMap {
    fn insert(&mut self, t: i64, c: [f64; 3]) {
        if self.v.insert(t, c).is_none() {
            self.keys.push(t);
        }
    }
    fn len(&self) -> usize {
        self.keys.len()
    }
    fn iter(&self) -> impl Iterator<Item = (i64, [f64; 3])> + '_ {
        self.keys.iter().map(|t| (*t, self.v[t]))
    }
}

fn unit(v: &[f32]) -> Vec<f32> {
    mm_core::np::unit_f32(v)
}

/// review_server.look(piece, boxes): the boxes' face and body, worked out (with any others wanted: [`make_looks`])
/// unless kept.
fn look(srv: &Server, p: &Proj, boxes: &OMap) -> Look {
    let w = samples(boxes);
    let k = sample_key(&w);
    if let Some(l) = p.looks.map.lock().unwrap().get(&k) {
        return l.clone();
    }
    make_looks(srv, p, &[w]);
    p.looks.map.lock().unwrap().get(&k).cloned().unwrap_or((None, None))
}

/// review_server.likeness: (score, words) on the scan's scale (questions.score: face_term + body_term).
fn likeness(a: &Look, b: &Look) -> (f64, Vec<String>) {
    let (mut s, mut parts) = (0.0, vec![]);
    if let (Some(x), Some(y)) = (&a.0, &b.0) {
        let sim = mm_core::np::sdot(x, y) as f64;
        s += mm_scan::questions::face_term(sim);
        parts.push(format!("faces {sim:.2}"));
    }
    if let (Some(x), Some(y)) = (&a.1, &b.1) {
        let sim = mm_core::np::sdot(x, y) as f64;
        s += mm_scan::questions::body_term(sim);
        parts.push(format!("bodies {sim:.2}"));
    }
    (s, parts)
}

fn boxj(c: &[f64; 3]) -> Py {
    Py::List(R::from_cs(c).iter().map(|v| Py::Float(py_round(*v, 1))).collect())
}

/// review_server.your_box_questions(edits).
pub fn questions(srv: &Server, p: &Proj, edits: &Py, facts: &[Py]) -> Result<Vec<Py>> {
    let mut e2 = edits.clone();
    if let Some(d) = e2.as_dict_mut() {
        if !d.contains("cuts") {
            d.insert("cuts", Py::Dict(Dict::new()));
        }
    }
    let pf = R::resolve(&p.auto, &e2, &p.mats, p.n, &R::links_for(edits), true)?;
    let gone: HashSet<String> = edits.get("not_face").as_dict().map(|d| d.keys().map(String::from).collect()).unwrap_or_default();
    let manual = edits.get("manual").as_dict().cloned().unwrap_or_default();
    // piece -> {t: c} (its own detections, or your box), in first-seen order
    let mut at_keys: Vec<String> = vec![];
    let mut at: HashMap<String, OMap> = HashMap::new();
    let mut tid_of: HashMap<String, String> = HashMap::new();
    for (t, f) in pf.iter().enumerate() {
        for x in f {
            tid_of.insert(x.piece.clone(), x.tid.clone());
            if x.kind == "obs" || x.kind == "key" || manual.contains(&x.piece) {
                if !at.contains_key(&x.piece) {
                    at_keys.push(x.piece.clone());
                }
                at.entry(x.piece.clone()).or_default().insert(t as i64, x.c);
            }
        }
    }
    let yours: Vec<String> = at_keys.iter().filter(|q| piece_kind(&p.real, q) == "yours" && !gone.contains(*q)).cloned().collect();
    if yours.is_empty() {
        return Ok(vec![]);
    }
    let mut inv = HashMap::new();
    let part = mm_core::facts::partition(facts);
    let names: HashMap<String, String> = edits.get("people").as_dict().map(|d| {
        d.iter().map(|(k, pp)| (format!("@{k}"), pp.get("name").as_str().unwrap_or("").to_string())).collect()
    }).unwrap_or_default();
    let persons: Vec<serde_json::Value> = people_of(&p.real, &pf).into_iter().filter(|q| q["kind"] == "scan" || q["kind"] == "yours").collect();
    let scan_mats: Vec<mm_scan::np::M23> = p.mats.iter().copied().collect();
    // twice: once to list the looks it compares (worked out together: make_looks), then with them
    let mut run = |want: Option<&RefCell<Vec<Vec<(i64, [f64; 3])>>>>| -> Vec<Py> {
        let look = |boxes: &OMap| -> Look {
            match want {
                Some(w) => {
                    w.borrow_mut().push(samples(boxes));
                    (None, None)
                }
                None => look(srv, p, boxes),
            }
    };
    let mut out = vec![];
    for mid in &yours {
        let mine = &at[mid];
        let split = mid.contains('~');
        let mut ts: Vec<i64> = mine.keys.clone();
        ts.sort();
        let drawn: Vec<i64> = if let Some(m) = manual.get(mid) {
            let mut s: Vec<i64> = vec![];
            for k in ["keys", "prop"] {
                for (kk, _) in m.get(k).as_dict().map(|d| d.iter().collect::<Vec<_>>()).unwrap_or_default() {
                    if let Ok(u) = kk.trim().parse::<i64>() {
                        if mine.v.contains_key(&u) && !s.contains(&u) {
                            s.push(u);
                        }
                    }
                }
            }
            s.sort();
            if s.is_empty() { ts.clone() } else { s }
        } else {
            ts.clone()
        };
        let did = format!("whose:{mid}");
        let chosen: Option<String> = facts.iter().filter(|f| f.get("decision").as_str() == Some(did.as_str())).last()
            .and_then(|f| f.get("answer").as_str().map(String::from));
        let base = mid.split('~').next().unwrap();
        let mine_tid = tid_of.get(mid).cloned();
        let not_them: HashSet<String> = if split {
            at_keys.iter().filter(|q| q.split('~').next().unwrap() == base && *q != mid && tid_of.contains_key(*q))
                .map(|q| tid_of[q].clone()).filter(|t| Some(t) != mine_tid.as_ref()).collect()
        } else {
            HashSet::new()
        };
        let mut own = OMap::default();
        for t in &drawn {
            own.insert(*t, mine.v[t]);
        }
        for q in &at_keys {
            if q != mid && tid_of.get(q) == tid_of.get(mid) {
                for (t, c) in at[q].iter() {
                    own.insert(t, c);
                }
            }
        }
        let me = look(&own);
        let cm = part.c(mid);
        let mut cands: Vec<(f64, Py)> = vec![];
        for pp in &persons {
            let tid = pp["tid"].as_str().unwrap_or("").to_string();
            let ps: Vec<String> = pp["pieces"].as_array().into_iter().flatten().filter_map(|x| x.as_str())
                .filter(|q| at.contains_key(*q) && !gone.contains(*q) && *q != mid).map(String::from).collect();
            if ps.is_empty() {
                continue;
            }
            let is_chosen = chosen.as_ref().is_some_and(|c| ps.contains(c));
            let c0 = part.c(&ps[0]);
            let kept = part.kept.contains(&(cm.clone(), c0.clone())) || part.kept.contains(&(c0.clone(), cm.clone()));
            if !is_chosen && (Some(&tid) == mine_tid.as_ref() || not_them.contains(&tid) || kept) {
                continue;
            }
            let mut obs = OMap::default();
            for q in &ps {
                for (t, c) in at[q].iter() {
                    obs.insert(t, c);
                }
            }
            let mut near: Option<(f64, i64, f64)> = None;
            for tm in &drawn {
                let mut to = obs.keys[0];
                for &u in &obs.keys {
                    if (u - tm).abs() < (to - tm).abs() {
                        to = u;
                    }
                }
                let (p0, s0) = mm_scan::geom::to_room(&scan_mats, *tm, &mine.v[tm], &mut inv);
                let (p1, s1) = mm_scan::geom::to_room(&scan_mats, to, &obs.v[&to], &mut inv);
                let raw = (p0[0] - p1[0]).hypot(p0[1] - p1[1]) / ((s0 + s1) / 2.0);
                let cost = raw + (to - tm).abs() as f64 / YOURS_FRAMES_PER_HEAD;
                if near.is_none_or(|n| cost < n.0) {
                    near = Some((cost, (to - tm).abs(), raw));
                }
            }
            let near = near.unwrap();
            let (sim, words) = likeness(&me, &look(&obs));
            let mut piece = ps[0].clone();
            for q in &ps {
                if at[q].len() > at[&piece].len() {
                    piece = q.clone();
                }
            }
            if is_chosen {
                piece = chosen.clone().unwrap();
            }
            let mut tb = obs.keys[0];
            for &u in &obs.keys {
                if obs.v[&u][2] > obs.v[&tb][2] {
                    tb = u;
                }
            }
            let rank = sim - near.0 / 10.0;
            let why = if words.is_empty() {
                format!("{} frames away, nothing to compare", near.1)
            } else {
                let mut w = words.clone();
                w.push(format!("{} frames away", near.1));
                w.join(", ")
            };
            let mut d = Dict::new();
            d.insert("piece", Py::from(piece.as_str()));
            d.insert("tid", Py::from(tid.as_str()));
            d.insert("name", Py::from(names.get(&tid).cloned().unwrap_or_default()));
            d.insert("t", Py::Int(tb));
            d.insert("box", boxj(&obs.v[&tb]));
            d.insert("rank", Py::Float(rank));
            d.insert("likeness", Py::Float(py_round(sim, 2)));
            d.insert("why", Py::from(why));
            cands.push((rank, Py::Dict(d)));
        }
        cands.sort_by(|a, b| b.0.total_cmp(&a.0)); // stable, as sorted(key=-rank)
        let mut keys: Vec<i64> = manual.get(mid).and_then(|m| m.get("keys").as_dict()).map(|d| {
            d.keys().filter_map(|k| k.trim().parse::<i64>().ok()).filter(|k| mine.v.contains_key(k)).collect()
        }).unwrap_or_default();
        keys.sort();
        if keys.is_empty() {
            keys = vec![drawn[drawn.len() / 2]];
        }
        let mut show = vec![];
        for t in [keys[0], *keys.last().unwrap()] {
            if show.iter().any(|s: &Py| s.get("t").as_i64() == Some(t)) {
                continue;
            }
            let mut d = Dict::new();
            d.insert("t", Py::Int(t));
            d.insert("piece", boxj(&mine.v[&t]));
            d.insert("person", Py::Null);
            show.push(Py::Dict(d));
        }
        let what = if split { "a part you split off" } else { "a mask you added" };
        let mut opts: Vec<Py> = cands.iter().map(|c| c.1.get("piece").clone()).collect();
        opts.push(Py::from(mm_core::facts::A_SOMEONE_NEW));
        let mut ev = Dict::new();
        ev.insert("manual", Py::Bool(!split));
        ev.insert("split", Py::Bool(split));
        ev.insert("frames", Py::from(ts.len()));
        ev.insert("first", Py::Int(ts[0]));
        ev.insert("last", Py::Int(*ts.last().unwrap()));
        ev.insert("candidates", Py::from(cands.len()));
        let mut about = Dict::new();
        about.insert("piece", Py::from(mid.as_str()));
        let mut q = Dict::new();
        q.insert("id", Py::from(did.as_str()));
        q.insert("kind", Py::from("whose"));
        q.insert("about", Py::Dict(about));
        q.insert("question", Py::from(format!("Whose face is this ({what})?")));
        q.insert("options", Py::List(opts));
        q.insert("candidates", Py::List(cands.into_iter().map(|c| c.1).collect()));
        q.insert("evidence", Py::Dict(ev));
        q.insert("why", Py::from(format!("{what}; everyone is offered, the most alike first (faces, then bodies, then nearest in time and place)")));
        q.insert("show", Py::List(show));
        for k in ["answer", "by", "rule_answer", "rule_by"] {
            q.insert(k, Py::Null);
        }
        out.push(Py::Dict(q));
    }
    out
    };
    let want = RefCell::new(vec![]);
    run(Some(&want));
    make_looks(srv, p, &want.into_inner());
    Ok(run(None))
}
