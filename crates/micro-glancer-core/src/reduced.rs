//! The coarse strided levels of a mosaic, served from each member plane's every 8th
//! pixel, read once and kept.
//!
//! A mosaic's levels made by stride (see `source.rs`, `Downsample::Stride`) read every
//! f-th pixel of each member, for f = 2, 4, 8, ... A plate shown whole reads its
//! coarsest level first and then the finer ones, so each member plane (a Columbus
//! field's channel: a file of its own, one LZW strip) was decoded again for every level.
//!
//! For f >= 8 a member's pixels on the grid of f are a subset of its pixels on the grid
//! of 8: the member's first pixel on the grid of f, (-corner) mod f, is its first on the
//! grid of 8 plus a multiple of 8. So the first read of a member plane at any of these
//! levels reads the plane's every 8th pixel (micro-reader's stepped read, as the level
//! of 8 itself reads it: no more than that level decodes), keeps it, and every coarser
//! level takes its pixels from it. The pixels are the ones the stepped reads give.
//!
//! What is kept is bounded: one store for the process, its limit the part of the gate's
//! budget a viewer keeps (taken from micro-reader's cache share, `Gate::keep`: Bugra,
//! 2026-12-16), so reading and keeping stay within one budget. Least recently used
//! planes leave first; an image's planes leave with its levels ([`Scope`]). A plane whose every 8th pixel exceeds [`PLANE_MAX`] is not kept (its level reads as
//! before). Two threads that miss the same plane both read it; one copy is kept. No
//! thread waits for another's read: a thread that waited could be running other
//! parallel work beneath that read (rayon runs queued work on a waiting thread), which
//! is how micro-reader's reads hung (2026-12-15).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use microgate::arrays::{read, region, sliced, DType, Out, ReadError, Source, SourceRef};

/// The finest factor served from the store; its pixels are what is kept.
pub const BASE: u64 = 8;
/// The largest member plane's every 8th pixel kept, in bytes (a plane of 64 MB).
pub const PLANE_MAX: u64 = 1 << 20;

/// (image's scope, member, its index along the leading axes)
type Key = (u64, usize, Vec<u64>);

#[derive(Default)]
struct State {
    /// ordered by key, so a scope's planes are one range ([`Store::forget`])
    planes: BTreeMap<Key, (Arc<Vec<u8>>, u64)>,
    /// least recently used first
    order: BTreeMap<u64, Key>,
    clock: u64,
    bytes: u64,
}

/// The kept planes of the process's images.
pub struct Store {
    state: Mutex<State>,
    /// what it may hold now, asked on every plane kept (the gate's grant can change)
    limit: Box<dyn Fn() -> u64 + Send + Sync>,
    next: AtomicU64,
}

impl Store {
    /// A store keeping at most `limit()` bytes.
    pub fn new(limit: impl Fn() -> u64 + Send + Sync + 'static) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(State::default()),
            limit: Box::new(limit),
            next: AtomicU64::new(0),
        })
    }

    /// Forget every plane of scope `id`.
    fn forget(&self, id: u64) {
        let mut s = self.state.lock().expect("reduced store");
        let keys: Vec<Key> = s
            .planes
            .range((id, 0, Vec::new())..(id + 1, 0, Vec::new()))
            .map(|(k, _)| k.clone())
            .collect();
        for k in keys {
            if let Some((p, used)) = s.planes.remove(&k) {
                s.order.remove(&used);
                s.bytes -= p.len() as u64;
            }
        }
    }

    fn get(&self, key: &Key) -> Option<Arc<Vec<u8>>> {
        let mut s = self.state.lock().expect("reduced store");
        s.clock += 1;
        let clock = s.clock;
        let (plane, used) = s.planes.get_mut(key)?;
        let (plane, old) = (plane.clone(), std::mem::replace(used, clock));
        s.order.remove(&old);
        s.order.insert(clock, key.clone());
        Some(plane)
    }

    fn put(&self, key: Key, plane: Arc<Vec<u8>>) {
        let n = plane.len() as u64;
        let limit = (self.limit)();
        let mut s = self.state.lock().expect("reduced store");
        if n > limit || s.planes.contains_key(&key) {
            return;
        }
        s.clock += 1;
        let clock = s.clock;
        s.order.insert(clock, key.clone());
        s.planes.insert(key, (plane, clock));
        s.bytes += n;
        while s.bytes > limit {
            let Some((_, old)) = s.order.pop_first() else {
                break;
            };
            if let Some((p, _)) = s.planes.remove(&old) {
                s.bytes -= p.len() as u64;
            }
        }
    }

    /// Bytes kept now.
    #[cfg(test)]
    fn bytes(&self) -> u64 {
        self.state.lock().expect("reduced store").bytes
    }
}

/// One image's part of the store: its levels share it, and its planes leave the store
/// when the last of them goes (the image closed).
pub struct Scope {
    store: Arc<Store>,
    id: u64,
}

impl Scope {
    pub fn new(store: &Arc<Store>) -> Arc<Self> {
        Arc::new(Self {
            store: store.clone(),
            id: store.next.fetch_add(1, Ordering::Relaxed),
        })
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        self.store.forget(self.id);
    }
}

/// Member `index`'s (array `src`) pixels on the grid of `f` (>= 8, a multiple of 8)
/// from `phase` on in y and x, every `fz`-th along `z`, taken from the store: the view
/// `sliced(src, [0.., phase], shape, [1.., fz, f, f])` gives. None where the member's
/// planes are too large to keep (see [`PLANE_MAX`]) or `f` is not a multiple of 8.
pub fn level(
    scope: &Arc<Scope>,
    index: usize,
    src: &SourceRef,
    phase: [u64; 2],
    f: u64,
    (z, fz): (Option<usize>, u64),
) -> Option<SourceRef> {
    let s = src.shape();
    let n = s.len();
    if n < 2 || f < BASE || !f.is_multiple_of(BASE) {
        return None;
    }
    let base = [phase[0] % BASE, phase[1] % BASE];
    let base_size = [
        s[n - 2].saturating_sub(base[0]).div_ceil(BASE),
        s[n - 1].saturating_sub(base[1]).div_ceil(BASE),
    ];
    if base_size[0] * base_size[1] * src.dtype().size() as u64 > PLANE_MAX {
        return None;
    }
    let fz = fz.max(1);
    let mut shape = s.to_vec();
    if let Some(z) = z {
        shape[z] = s[z].div_ceil(fz);
    }
    shape[n - 2] = s[n - 2].saturating_sub(phase[0]).div_ceil(f);
    shape[n - 1] = s[n - 1].saturating_sub(phase[1]).div_ceil(f);
    Some(Arc::new(Level {
        scope: scope.clone(),
        index,
        src: src.clone(),
        base,
        base_size,
        offset: [(phase[0] - base[0]) / BASE, (phase[1] - base[1]) / BASE],
        every: f / BASE,
        z: z.map(|z| (z, fz)),
        shape,
    }))
}

/// See [`level`].
struct Level {
    scope: Arc<Scope>,
    index: usize,
    src: SourceRef,
    /// the member's first pixel on the grid of 8 (y, x), and its plane's size there
    base: [u64; 2],
    base_size: [u64; 2],
    /// pixel `k` of this level is pixel `offset + k * every` of the plane on the grid of 8
    offset: [u64; 2],
    every: u64,
    z: Option<(usize, u64)>,
    shape: Vec<u64>,
}

impl Level {
    /// The leading index of the member for this level's leading index `i` along axis `a`.
    fn lead(&self, a: usize, i: u64) -> u64 {
        match self.z {
            Some((z, fz)) if z == a => i * fz,
            _ => i,
        }
    }

    /// The member's planes on the grid of 8 at the leading indices `start .. stop` of
    /// this level, in C order of those indices: kept ones from the store, the others
    /// read in one stepped read (all of them when any is missing) and kept.
    fn planes(
        &self,
        start: &[u64],
        stop: &[u64],
        threads: usize,
    ) -> Result<Vec<Arc<Vec<u8>>>, ReadError> {
        let lead = start.len();
        let size: Vec<u64> = (0..lead).map(|a| stop[a] - start[a]).collect();
        let count: u64 = size.iter().product();
        let keys: Vec<Key> = (0..count)
            .map(|mut i| {
                // the i-th index of the box in C order
                let mut key = vec![0u64; lead];
                for a in (0..lead).rev() {
                    key[a] = self.lead(a, start[a] + i % size[a]);
                    i /= size[a];
                }
                (self.scope.id, self.index, key)
            })
            .collect();
        let store = &self.scope.store;
        let kept: Vec<Option<Arc<Vec<u8>>>> = keys.iter().map(|k| store.get(k)).collect();
        if kept.iter().all(Option::is_some) {
            return Ok(kept.into_iter().map(Option::unwrap).collect());
        }
        // the member's every 8th pixel at those leading indices, in one stepped read
        let s = self.src.shape();
        let n = s.len();
        let mut b0 = vec![0u64; n];
        let mut b1 = s.to_vec();
        let mut step = vec![1u64; n];
        for a in 0..lead {
            b0[a] = self.lead(a, start[a]);
            b1[a] = self.lead(a, stop[a] - 1) + 1;
            if let Some((z, fz)) = self.z {
                if z == a {
                    step[a] = fz;
                }
            }
        }
        b0[n - 2] = self.base[0];
        b0[n - 1] = self.base[1];
        step[n - 2] = BASE;
        step[n - 1] = BASE;
        let view = sliced(self.src.clone(), &b0, &b1, &step)?;
        let all = read(view.as_ref(), &vec![0; n], view.shape(), threads)?;
        let one = (self.base_size[0] * self.base_size[1]) as usize * self.src.dtype().size();
        if all.len() != one * keys.len() {
            return Err(ReadError::new(format!(
                "a member's every 8th pixel: {} bytes read for {} planes of {one}",
                all.len(),
                keys.len()
            )));
        }
        Ok(keys
            .into_iter()
            .zip(all.chunks_exact(one))
            .map(|(key, bytes)| {
                let plane = Arc::new(bytes.to_vec());
                store.put(key, plane.clone());
                plane
            })
            .collect())
    }
}

impl Source for Level {
    fn shape(&self) -> &[u64] {
        &self.shape
    }

    fn dtype(&self) -> DType {
        self.src.dtype()
    }

    fn read_into(
        &self,
        start: &[u64],
        stop: &[u64],
        out: &Out,
        threads: usize,
    ) -> Result<(), ReadError> {
        let r = region(&self.shape, start, stop)?;
        if out.dtype() != self.dtype() {
            return Err(ReadError::new(format!(
                "reading {} into a {} destination",
                self.dtype().name(),
                out.dtype().name()
            )));
        }
        if r.contains(&0) {
            return Ok(());
        }
        let n = self.shape.len();
        let planes = self.planes(&start[..n - 2], &stop[..n - 2], threads)?;
        let item = self.dtype().size();
        let (h, w) = (r[n - 2] as usize, r[n - 1] as usize);
        let bw = self.base_size[1] as usize;
        let mut buf = vec![0u8; planes.len() * h * w * item];
        for (plane, dst) in planes.iter().zip(buf.chunks_exact_mut(h * w * item)) {
            for y in 0..h {
                let sy = (self.offset[0] + (start[n - 2] + y as u64) * self.every) as usize;
                for x in 0..w {
                    let sx = (self.offset[1] + (start[n - 1] + x as u64) * self.every) as usize;
                    let from = (sy * bw + sx) * item;
                    let to = (y * w + x) * item;
                    dst[to..to + item].copy_from_slice(&plane[from..from + item]);
                }
            }
        }
        // SAFETY: this read owns its region of the destination (Source::read_into's
        // contract), and only this thread writes it.
        unsafe { out.write(&r, &buf) }
    }

    fn cost(&self, start: &[u64], stop: &[u64], threads: usize) -> Result<u64, ReadError> {
        // the output and, when planes are missing, the stepped read of them
        let r = region(&self.shape, start, stop)?;
        let n = self.shape.len();
        let planes: u64 = r[..n - 2].iter().product();
        let item = self.dtype().size() as u64;
        let base = planes * self.base_size[0] * self.base_size[1] * item;
        let mut s0 = vec![0u64; n];
        let mut s1 = self.src.shape().to_vec();
        for a in 0..n - 2 {
            s0[a] = self.lead(a, start[a]);
            s1[a] = self.lead(a, stop[a].max(1) - 1) + 1;
        }
        s1[n - 2] = s0[n - 2] + 1;
        s1[n - 1] = s0[n - 1] + 1;
        let read = self.src.cost(&s0, &s1, threads)?;
        Ok(r.iter().product::<u64>() * item + 2 * base + read)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    /// A u16 array of `shape` whose value at (lead..., y, x) is a hash of its index;
    /// counts its reads.
    struct Counted(Vec<u64>, AtomicUsize);

    fn value(index: &[u64]) -> u16 {
        index
            .iter()
            .fold(17u64, |h, &i| h.wrapping_mul(31).wrapping_add(i)) as u16
    }

    impl Source for Counted {
        fn shape(&self) -> &[u64] {
            &self.0
        }
        fn dtype(&self) -> DType {
            DType::UInt16
        }
        fn read_into(
            &self,
            start: &[u64],
            stop: &[u64],
            out: &Out,
            _: usize,
        ) -> Result<(), ReadError> {
            self.1.fetch_add(1, Ordering::SeqCst);
            let r = region(&self.0, start, stop)?;
            let mut buf = Vec::new();
            let mut at = start.to_vec();
            let total: u64 = r.iter().product();
            for _ in 0..total {
                buf.extend_from_slice(&value(&at).to_ne_bytes());
                let mut a = at.len();
                while a > 0 {
                    a -= 1;
                    at[a] += 1;
                    if at[a] < stop[a] {
                        break;
                    }
                    at[a] = start[a];
                }
            }
            unsafe { out.write(&r, &buf) }
        }
        fn cost(&self, start: &[u64], stop: &[u64], _: usize) -> Result<u64, ReadError> {
            Ok(region(&self.0, start, stop)?.iter().product::<u64>() * 2)
        }
    }

    #[test]
    fn coarser_levels_give_the_stepped_pixels_and_read_each_plane_once() {
        // (c, z, y, x): 3 channels, 5 planes of 203 x 157, at odd corners
        let src: SourceRef = Arc::new(Counted(vec![3, 5, 203, 157], AtomicUsize::new(0)));
        let store = Store::new(|| 64 << 20);
        let scope = Scope::new(&store);
        for corner in [[0u64, 0u64], [13, 5], [101, 77]] {
            for (f, fz) in [(8u64, 1u64), (16, 2), (32, 1), (64, 4), (128, 1)] {
                let phase = [(f - corner[0] % f) % f, (f - corner[1] % f) % f];
                let s = src.shape().to_vec();
                if phase[0] >= s[2] || phase[1] >= s[3] {
                    continue;
                }
                let want_view =
                    sliced(src.clone(), &[0, 0, phase[0], phase[1]], &s, &[1, fz, f, f]).unwrap();
                let shape = want_view.shape().to_vec();
                let want = read(want_view.as_ref(), &[0; 4], &shape, 1).unwrap();
                let got_view =
                    level(&scope, corner[0] as usize, &src, phase, f, (Some(1), fz)).unwrap();
                assert_eq!(got_view.shape(), &shape[..]);
                let got = read(got_view.as_ref(), &[0; 4], &shape, 1).unwrap();
                assert_eq!(got, want, "corner {corner:?}, f {f}, fz {fz}");
                // a part of it
                let (a, b) = (
                    [1, 0, shape[2] / 3, shape[3] / 2],
                    [3, shape[1], shape[2], shape[3]],
                );
                if a.iter().zip(&b).all(|(a, b)| a < b) {
                    let part = read(got_view.as_ref(), &a, &b, 1).unwrap();
                    let whole = read(want_view.as_ref(), &a, &b, 1).unwrap();
                    assert_eq!(part, whole);
                }
            }
        }
        assert!(store.bytes() > 0);
    }

    #[test]
    fn a_kept_plane_is_not_read_again_and_the_budget_holds() {
        let counted = Arc::new(Counted(vec![2, 64, 64], AtomicUsize::new(0)));
        let src: SourceRef = counted.clone();
        // one plane on the grid of 8: 8 x 8 u16 = 128 bytes; room for 3
        let store = Store::new(|| 3 * 128);
        let scope = Scope::new(&store);
        let l16 = level(&scope, 0, &src, [0, 0], 16, (None, 1)).unwrap();
        let l32 = level(&scope, 0, &src, [0, 0], 32, (None, 1)).unwrap();
        read(l16.as_ref(), &[0, 0, 0], &[2, 4, 4], 1).unwrap();
        let after_first = counted.1.load(Ordering::SeqCst);
        read(l32.as_ref(), &[0, 0, 0], &[2, 2, 2], 1).unwrap();
        read(l16.as_ref(), &[1, 1, 1], &[2, 3, 3], 1).unwrap();
        assert_eq!(
            counted.1.load(Ordering::SeqCst),
            after_first,
            "a kept plane was read again"
        );
        // other members fill the store: the oldest planes leave
        for k in 1..4 {
            let l = level(&scope, k, &src, [0, 0], 16, (None, 1)).unwrap();
            read(l.as_ref(), &[0, 0, 0], &[2, 4, 4], 1).unwrap();
        }
        assert!(store.bytes() <= 3 * 128);
    }

    #[test]
    fn a_plane_too_large_to_keep_is_left_to_the_stepped_read() {
        let src: SourceRef = Arc::new(Counted(vec![1, 9000, 9000], AtomicUsize::new(0)));
        let scope = Scope::new(&Store::new(|| 1 << 30));
        assert!(level(&scope, 0, &src, [0, 0], 8, (None, 1)).is_none());
        assert!(level(&scope, 0, &src, [0, 0], 4, (None, 1)).is_none());
    }

    #[test]
    fn an_images_planes_leave_with_it_and_a_lower_limit_holds() {
        let limit = Arc::new(AtomicU64::new(1 << 20));
        let l = limit.clone();
        let store = Store::new(move || l.load(Ordering::SeqCst));
        let src: SourceRef = Arc::new(Counted(vec![4, 64, 64], AtomicUsize::new(0)));
        // two images: 4 planes of 128 bytes each
        let (a, b) = (Scope::new(&store), Scope::new(&store));
        for scope in [&a, &b] {
            let lv = level(scope, 0, &src, [0, 0], 16, (None, 1)).unwrap();
            read(lv.as_ref(), &[0, 0, 0], &[4, 4, 4], 1).unwrap();
        }
        assert_eq!(store.bytes(), 2 * 4 * 128);
        // image a closes: its levels go, and its planes with them
        drop(a);
        assert_eq!(store.bytes(), 4 * 128);
        // the gate grants less: the next plane kept brings the store under it
        limit.store(2 * 128, Ordering::SeqCst);
        let c = Scope::new(&store);
        let lv = level(&c, 0, &src, [0, 0], 16, (None, 1)).unwrap();
        read(lv.as_ref(), &[0, 0, 0], &[1, 4, 4], 1).unwrap();
        assert!(store.bytes() <= 2 * 128);
        drop((b, c, lv));
        assert_eq!(store.bytes(), 0);
    }
}
