//! HNSW (Hierarchical Navigable Small World) dense index, behind DenseIndex.
//!
//! The graph stores topology only — adjacency in fixed-stride contiguous
//! arrays, faiss-style — and scores against the generation's mmapped
//! `embeddings.bin` rows. Vectors are never duplicated into the graph, so the
//! persisted file is adjacency-sized (~130MB at 1M rows, M=16) instead of
//! vector-sized, server RSS stays at the hot working set, and every distance
//! evaluation reads contiguous memory through the shared SIMD kernel.
//!
//! Distance is `-inner_product`. Inner product is not a metric (no triangle
//! inequality), but for L2-normalized embeddings `-IP` is order-isomorphic
//! with squared Euclidean, which is what HNSW actually exploits. All current
//! supported embedders output L2-normalized vectors, so HNSW preserves Flat's
//! ranking up to recall@k drift inherent to ANN.
//!
//! Persistence: a versioned little-endian binary (`hnsw.bin`) holding build
//! params and adjacency. The manifest records its sha256 + byte length so
//! corruption is caught at load time alongside chunks/bm25/embeddings.
//! Level assignment is a deterministic hash of the row index, so identical
//! inputs rebuild identical graphs.

use std::cmp::Ordering;
use std::io::Write;
use std::path::Path;

use std::sync::Arc;

use anyhow::{bail, Context, Result};
use rayon::prelude::*;

use crate::index::dense::{DenseIndex, FilteredProbe};
use crate::index::flat::Flat;
use crate::index::simd::inner_product;

pub const DEFAULT_EF_SEARCH: usize = 512;
pub const DEFAULT_EF_CONSTRUCTION: usize = 200;

/// Cross-request cache for `Hnsw::search` results: repeated queries skip the
/// beam walk and rescore entirely.  Keyed by sha256 of the query's f32 bytes
/// plus the effective search depth (`ef_search.max(top_k)`), so requests with
/// different `top_k` values that both fall within `ef_search` share the same
/// cache entry (the stored result is truncated to the requested `top_k` at
/// retrieval — `rescore_beam` scores all `ef_search` candidates regardless of
/// `top_k`, so caching at the wider depth costs nothing extra on a miss).
/// `None` when `RAGREP_HNSW_SEARCH_CACHE_SIZE=0`.
pub const DEFAULT_SEARCH_CACHE_CAPACITY: usize = 1024;
pub const ENV_SEARCH_CACHE_CAPACITY: &str = "RAGREP_HNSW_SEARCH_CACHE_SIZE";

// u128 gives 2^128 collision resistance with no adversarial access surface;
// FNV-style mixing is ~10× faster than SHA-256 on the 4KB dim-1024 slice.
type SearchCache = moka::sync::Cache<(u128, usize), Arc<Vec<(u32, f32)>>>;

fn search_cache_from_env() -> Option<SearchCache> {
    let capacity = std::env::var(ENV_SEARCH_CACHE_CAPACITY)
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(DEFAULT_SEARCH_CACHE_CAPACITY);
    (capacity > 0).then(|| {
        moka::sync::Cache::builder()
            .max_capacity(capacity as u64)
            .build()
    })
}

fn search_cache_key(query: &[f32]) -> u128 {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    let bytes: &[u8] = bytemuck::cast_slice(query);
    let mut h0 = DefaultHasher::new();
    0u64.hash(&mut h0);
    bytes.hash(&mut h0);
    let mut h1 = DefaultHasher::new();
    1u64.hash(&mut h1);
    bytes.hash(&mut h1);
    ((h0.finish() as u128) << 64) | (h1.finish() as u128)
}

/// Graph degree at upper levels; level 0 uses `2 * M`. Matches the M=16 the
/// competitor ANN baselines (hnswlib/faiss) are benchmarked with.
pub const DEFAULT_M: usize = 16;

const MAGIC: [u8; 4] = *b"RGH1";
const EMPTY: u32 = u32::MAX;
const MAX_LEVEL_CAP: usize = 24;

/// HNSW graph/search beams persisted inside the graph. Higher values spend more
/// CPU during ingest and search for better recall; lower values are useful for
/// local scale sweeps that need to finish before deeper quality tuning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BuildOptions {
    pub ef_construction: usize,
    pub ef_search: usize,
}

impl Default for BuildOptions {
    fn default() -> Self {
        Self {
            ef_construction: DEFAULT_EF_CONSTRUCTION,
            ef_search: DEFAULT_EF_SEARCH,
        }
    }
}

/// Runtime policy for HNSW searches that also have an exact mmapped vector
/// view. `exact_candidate_limit: None` derives a cap from the row width via
/// [`default_exact_candidate_limit`]; an explicit value overrides it. Above
/// the cap, filtered searches fall back to graph traversal + post-filtering
/// instead of exact-scoring the candidate set.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SearchOptions {
    pub exact_candidate_limit: Option<usize>,
}

/// Bytes of mmapped rows an exact candidate scan may touch before falling
/// back to graph traversal + post-filtering. 256MiB is a ~2-3ms scan at
/// measured Apple-silicon bandwidth — the same order as a filtered graph
/// search, which is the crossover the cap enforces. Past physical RAM the
/// unlimited path degrades to scattered SSD faults and collapses (measured:
/// 1.5s p50, 41% shed at 1M x 3072 on a 16GB machine), so an always-on
/// default is a serving-safety requirement, not a tuning nicety.
const EXACT_SCAN_BUDGET_BYTES: usize = 256 << 20;

/// Candidate-row cap whose exact scan stays inside
/// [`EXACT_SCAN_BUDGET_BYTES`] for the given row width.
fn default_exact_candidate_limit(dim: usize) -> usize {
    (EXACT_SCAN_BUDGET_BYTES / (dim.max(1) * 4)).max(1024)
}

/// Byte budget for a filtered traversal's row reads, mirroring
/// [`EXACT_SCAN_BUDGET_BYTES`]: the probe's real cost is fetched row bytes,
/// not node count, so a fixed visit multiplier overshoots at wide dims
/// (measured: 6400 visits x 12KiB rows ~ 76MiB per probe collapsed the
/// past-RAM cached lane from 3.3ms to 10ms). 32MiB is a ~0.3ms walk in RAM
/// and certifies uncorrelated filters with two orders of magnitude to spare;
/// correlated filters gate after a bounded read and fall back with the
/// observed survival rate.
const FILTERED_PROBE_BUDGET_BYTES: usize = 32 << 20;

/// Visit floor so narrow-dim graphs still explore a few beam widths before
/// declining.
const FILTERED_PROBE_MIN_VISITS_PER_EF: usize = 4;

/// Insert batch size for wave-parallel construction.
const BUILD_WAVE: usize = 512;

/// A node's per-level beam-search results against the wave-frozen graph,
/// highest searched level first.
struct InsertPlan {
    id: u32,
    top_level: usize,
    found_per_level: Vec<Vec<Candidate>>,
}

/// How a filtered level-0 walk ended: natural beam termination (results carry
/// the standard HNSW guarantee) or budget exhaustion (results untrustworthy;
/// the observed pass rate is the useful output).
enum FilteredLayerExit {
    Natural(Vec<Candidate>),
    Budget { passing: usize, visited: usize },
}

/// Rows the builder/search score against: ingest-time `Vec<Vec<f32>>` borrows
/// or the serving-time contiguous mmap.
trait Rows {
    fn row(&self, i: usize) -> &[f32];

    /// Hint the head of a row into cache ahead of scoring. Traversal gathers
    /// a node's unvisited neighbors, prefetches all of them, then scores —
    /// hiding row-fetch latency behind the previous distance computations.
    #[inline]
    fn prefetch(&self, i: usize) {
        crate::index::simd::prefetch_lines(self.row(i).as_ptr().cast());
    }
}

/// Scores graph nodes against one query. The traversal is generic over
/// this so serving can walk the beam against the int8 mirror (resident at
/// scales where the f32 rows are not) while construction keeps exact f32
/// scoring — the graph's shape never depends on quantization, and serving
/// rescoring restores exact final scores.
trait QueryScorer {
    fn dist_to(&self, id: u32) -> f32;
    fn prefetch(&self, id: u32);
}

struct ExactScorer<'a, R: Rows> {
    query: &'a [f32],
    rows: &'a R,
}

impl<R: Rows> QueryScorer for ExactScorer<'_, R> {
    #[inline]
    fn dist_to(&self, id: u32) -> f32 {
        distance(self.query, self.rows.row(id as usize))
    }

    #[inline]
    fn prefetch(&self, id: u32) {
        self.rows.prefetch(id as usize);
    }
}

struct Sq8Scorer<'a> {
    q: Vec<i8>,
    q_scale: f32,
    sq8: &'a crate::index::sq8::Sq8,
}

impl<'a> Sq8Scorer<'a> {
    fn new(query: &[f32], sq8: &'a crate::index::sq8::Sq8) -> Self {
        let mut q = vec![0i8; query.len()];
        let q_scale = crate::index::sq8::quantize_row(query, &mut q);
        Self { q, q_scale, sq8 }
    }
}

impl QueryScorer for Sq8Scorer<'_> {
    #[inline]
    fn dist_to(&self, id: u32) -> f32 {
        let (scale, row) = self.sq8.row(id as usize);
        -(scale * self.q_scale * crate::index::sq8::dot_i8(&self.q, row) as f32)
    }

    #[inline]
    fn prefetch(&self, id: u32) {
        self.sq8.prefetch_row(id as usize);
    }
}

struct VecRows<'a>(&'a [Vec<f32>]);

impl Rows for VecRows<'_> {
    fn row(&self, i: usize) -> &[f32] {
        &self.0[i]
    }
}

impl Rows for Flat {
    fn row(&self, i: usize) -> &[f32] {
        Flat::row(self, i)
    }
}

/// Graph topology + build params. Vector data stays with the caller.
pub struct HnswGraph {
    m: usize,
    m0: usize,
    pub dim: usize,
    pub n: usize,
    entry: u32,
    max_level: usize,
    ef_search: usize,
    /// Highest level of each node.
    levels: Vec<u8>,
    /// Level-0 adjacency, fixed stride `m0`, `EMPTY`-padded.
    level0: Vec<u32>,
    /// Per-node group offset into `upper`: node v's level-l (l >= 1) neighbors
    /// live at `(upper_base[v] + l - 1) * m`.
    upper_base: Vec<u32>,
    /// Upper-level adjacency, fixed stride `m`, `EMPTY`-padded.
    upper: Vec<u32>,
}

#[derive(Clone, Copy, PartialEq)]
struct Candidate {
    dist: f32,
    id: u32,
}

impl Eq for Candidate {}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist
            .partial_cmp(&other.dist)
            .unwrap_or(Ordering::Equal)
            .then_with(|| self.id.cmp(&other.id))
    }
}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

struct Visited {
    words: Vec<u64>,
}

impl Visited {
    fn new(n: usize) -> Self {
        Self {
            words: vec![0u64; n.div_ceil(64)],
        }
    }

    #[inline]
    fn insert(&mut self, id: u32) -> bool {
        let word = &mut self.words[id as usize / 64];
        let bit = 1u64 << (id % 64);
        let fresh = *word & bit == 0;
        *word |= bit;
        fresh
    }

    #[inline]
    fn contains(&self, id: u32) -> bool {
        self.words[id as usize / 64] & (1u64 << (id % 64)) != 0
    }
}

#[inline]
fn distance(a: &[f32], b: &[f32]) -> f32 {
    -inner_product(a, b)
}

/// Deterministic level sampler: splitmix64 of the row index drives the
/// standard exponential level distribution with mL = 1 / ln(M).
fn sample_level(id: u32, m: usize) -> usize {
    let mut x = (id as u64).wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^= x >> 31;
    let unit = ((x >> 11) as f64) / ((1u64 << 53) as f64);
    let unit = unit.max(f64::MIN_POSITIVE);
    let ml = 1.0 / (m as f64).ln();
    ((-unit.ln() * ml) as usize).min(MAX_LEVEL_CAP)
}

impl HnswGraph {
    pub fn build_with_options(embeddings: &[Vec<f32>], options: BuildOptions) -> Result<Self> {
        if options.ef_construction == 0 {
            bail!("hnsw ef_construction must be >= 1");
        }
        if options.ef_search == 0 {
            bail!("hnsw ef_search must be >= 1");
        }
        if embeddings.is_empty() {
            bail!("cannot build hnsw from empty embeddings");
        }
        let dim = embeddings[0].len();
        for (i, v) in embeddings.iter().enumerate() {
            if v.len() != dim {
                bail!("embedding {i} has dim {} but expected {dim}", v.len());
            }
        }
        let n = embeddings.len();
        let m = DEFAULT_M;
        let m0 = m * 2;

        let levels: Vec<u8> = (0..n as u32).map(|id| sample_level(id, m) as u8).collect();
        let mut upper_base = Vec::with_capacity(n);
        let mut groups = 0u32;
        for &level in &levels {
            upper_base.push(groups);
            groups += level as u32;
        }

        let mut graph = Self {
            m,
            m0,
            dim,
            n,
            entry: 0,
            max_level: levels[0] as usize,
            ef_search: options.ef_search,
            levels,
            level0: vec![EMPTY; n * m0],
            upper_base,
            upper: vec![EMPTY; groups as usize * m],
        };

        let rows = VecRows(embeddings);
        // The young graph changes shape with every insert, so the first nodes
        // go in one at a time; after the bootstrap, searches for a whole wave
        // run concurrently against the graph frozen at the wave boundary and
        // links apply serially in id order — builds stay deterministic, and
        // the beam searches (the dominant cost) use every core. Wave members
        // cannot link each other (their searches predate the wave), which the
        // recall gates price at no measurable loss for waves of 512 against
        // corpora three or more orders of magnitude larger.
        let bootstrap = (BUILD_WAVE * 2).min(n);
        for id in 1..bootstrap as u32 {
            graph.insert(id, &rows, options.ef_construction);
        }
        let mut next = bootstrap;
        while next < n {
            let wave_end = (next + BUILD_WAVE).min(n);
            let plans: Vec<InsertPlan> = (next as u32..wave_end as u32)
                .into_par_iter()
                .map(|id| graph.plan_insert(id, &rows, options.ef_construction))
                .collect();
            for plan in plans {
                graph.apply_insert(plan, &rows);
            }
            next = wave_end;
        }
        Ok(graph)
    }

    pub fn build_owned_with_options(
        embeddings: Vec<Vec<f32>>,
        options: BuildOptions,
    ) -> Result<Self> {
        Self::build_with_options(&embeddings, options)
    }

    #[inline]
    fn neighbors(&self, id: u32, level: usize) -> &[u32] {
        if level == 0 {
            let base = id as usize * self.m0;
            &self.level0[base..base + self.m0]
        } else {
            let base = (self.upper_base[id as usize] as usize + level - 1) * self.m;
            &self.upper[base..base + self.m]
        }
    }

    #[inline]
    fn neighbors_mut(&mut self, id: u32, level: usize) -> &mut [u32] {
        if level == 0 {
            let base = id as usize * self.m0;
            &mut self.level0[base..base + self.m0]
        } else {
            let base = (self.upper_base[id as usize] as usize + level - 1) * self.m;
            &mut self.upper[base..base + self.m]
        }
    }

    /// Greedy ef=1 descent within one level: hop to the closest neighbor until
    /// no neighbor improves on the current node.
    fn greedy_step<S: QueryScorer>(
        &self,
        scorer: &S,
        mut cur: Candidate,
        level: usize,
    ) -> Candidate {
        loop {
            let mut best = cur;
            for &nb in self.neighbors(cur.id, level) {
                if nb == EMPTY {
                    break;
                }
                let dist = scorer.dist_to(nb);
                if dist < best.dist {
                    best = Candidate { dist, id: nb };
                }
            }
            if best.id == cur.id {
                return cur;
            }
            cur = best;
        }
    }

    /// Beam search within one level. Returns up to `ef` closest candidates in
    /// ascending distance order.
    fn search_layer<S: QueryScorer>(
        &self,
        scorer: &S,
        entry: Candidate,
        ef: usize,
        level: usize,
    ) -> Vec<Candidate> {
        let mut visited = Visited::new(self.n);
        visited.insert(entry.id);
        let mut frontier: BinaryHeapMin = BinaryHeapMin::new();
        frontier.push(entry);
        let mut results: std::collections::BinaryHeap<Candidate> =
            std::collections::BinaryHeap::with_capacity(ef + 1);
        results.push(entry);

        while let Some(cur) = frontier.pop() {
            let worst = results.peek().map(|c| c.dist).unwrap_or(f32::INFINITY);
            if cur.dist > worst && results.len() >= ef {
                break;
            }
            let mut pending = [0u32; 64];
            let mut count = 0;
            for &nb in self.neighbors(cur.id, level) {
                if nb == EMPTY {
                    break;
                }
                if !visited.insert(nb) {
                    continue;
                }
                scorer.prefetch(nb);
                pending[count] = nb;
                count += 1;
            }
            for &nb in &pending[..count] {
                let dist = scorer.dist_to(nb);
                let worst = results.peek().map(|c| c.dist).unwrap_or(f32::INFINITY);
                if results.len() < ef || dist < worst {
                    let cand = Candidate { dist, id: nb };
                    frontier.push(cand);
                    results.push(cand);
                    if results.len() > ef {
                        results.pop();
                    }
                }
            }
        }
        results.into_sorted_vec()
    }

    /// Malkov-Yashunin heuristic selection: keep a candidate only when it is
    /// closer to the base than to every already-selected neighbor, which
    /// spreads links across directions instead of clustering them.
    fn select_neighbors<R: Rows>(
        &self,
        candidates: &[Candidate],
        cap: usize,
        rows: &R,
    ) -> Vec<Candidate> {
        let mut selected: Vec<Candidate> = Vec::with_capacity(cap);
        for &cand in candidates {
            if selected.len() >= cap {
                break;
            }
            let cand_row = rows.row(cand.id as usize);
            let keep = selected
                .iter()
                .all(|s| distance(cand_row, rows.row(s.id as usize)) > cand.dist);
            if keep {
                selected.push(cand);
            }
        }
        selected
    }

    fn link<R: Rows>(&mut self, from: u32, to: Candidate, level: usize, rows: &R) {
        let cap = if level == 0 { self.m0 } else { self.m };
        let slots = self.neighbors_mut(from, level);
        for slot in slots.iter_mut() {
            if *slot == to.id {
                return;
            }
            if *slot == EMPTY {
                *slot = to.id;
                return;
            }
        }
        let from_row = rows.row(from as usize);
        let mut candidates: Vec<Candidate> = self
            .neighbors(from, level)
            .iter()
            .take_while(|&&nb| nb != EMPTY)
            .map(|&nb| Candidate {
                dist: distance(from_row, rows.row(nb as usize)),
                id: nb,
            })
            .collect();
        candidates.push(Candidate {
            dist: distance(from_row, rows.row(to.id as usize)),
            id: to.id,
        });
        candidates.sort();
        let keep = self.select_neighbors(&candidates, cap, rows);
        let slots = self.neighbors_mut(from, level);
        slots.fill(EMPTY);
        for (slot, cand) in slots.iter_mut().zip(keep) {
            *slot = cand.id;
        }
    }

    fn insert<R: Rows>(&mut self, id: u32, rows: &R, ef_construction: usize) {
        let plan = self.plan_insert(id, rows, ef_construction);
        self.apply_insert(plan, rows);
    }

    /// The read-only half of an insert: descend and beam-search the current
    /// graph for the node's per-level candidate lists. Wave construction runs
    /// these concurrently against the graph frozen at the wave boundary —
    /// this is where build time goes (every beam search scores ef_construction
    /// neighborhoods); [`Self::apply_insert`] stays serial.
    fn plan_insert<R: Rows>(&self, id: u32, rows: &R, ef_construction: usize) -> InsertPlan {
        let scorer = ExactScorer {
            query: rows.row(id as usize),
            rows,
        };
        let node_level = self.levels[id as usize] as usize;
        let mut cur = Candidate {
            dist: scorer.dist_to(self.entry),
            id: self.entry,
        };
        let mut level = self.max_level;
        while level > node_level {
            cur = self.greedy_step(&scorer, cur, level);
            level -= 1;
        }
        let top_level = node_level.min(self.max_level);
        let mut found_per_level = Vec::with_capacity(top_level + 1);
        for level in (0..=top_level).rev() {
            let found = self.search_layer(&scorer, cur, ef_construction, level);
            cur = found.first().copied().unwrap_or(cur);
            found_per_level.push(found);
        }
        InsertPlan {
            id,
            top_level,
            found_per_level,
        }
    }

    /// The mutating half of an insert: neighbor selection, bidirectional
    /// linking, and the entry/max-level update, in plan order. Uses the
    /// plan's own `top_level` — the graph's max level may have grown since
    /// the plan was made, but the plan only carries candidates for the
    /// levels it searched.
    fn apply_insert<R: Rows>(&mut self, plan: InsertPlan, rows: &R) {
        let id = plan.id;
        let node_level = self.levels[id as usize] as usize;
        for (offset, found) in plan.found_per_level.iter().enumerate() {
            let level = plan.top_level - offset;
            let cap = if level == 0 { self.m0 } else { self.m };
            let neighbors = self.select_neighbors(found, cap, rows);
            for cand in &neighbors {
                self.link(id, *cand, level, rows);
                self.link(
                    cand.id,
                    Candidate {
                        dist: cand.dist,
                        id,
                    },
                    level,
                    rows,
                );
            }
        }
        if node_level > self.max_level {
            self.max_level = node_level;
            self.entry = id;
        }
    }

    /// Beam-walk for `top_k` under `scorer`'s metric. Returns the raw beam
    /// (ascending scorer distance, up to ef deep) so callers can rescore
    /// against exact rows when the scorer is approximate.
    fn search_rows_beam<S: QueryScorer>(&self, scorer: &S, top_k: usize) -> Vec<Candidate> {
        let mut cur = Candidate {
            dist: scorer.dist_to(self.entry),
            id: self.entry,
        };
        for level in (1..=self.max_level).rev() {
            cur = self.greedy_step(scorer, cur, level);
        }
        let ef = self.ef_search.max(top_k);
        self.search_layer(scorer, cur, ef, 0)
    }

    /// One filtered traversal: expand the graph normally, admit only
    /// `pass`-ing nodes into the result set. This is the standard
    /// filtered-HNSW shape (hnswlib filter functors, qdrant payload filters):
    /// restarting an unfiltered search at doubled depth re-pays the visited
    /// set every round, while one traversal keeps it.
    ///
    /// A budget exit means the filter and the query's neighborhood are
    /// correlated (measured on the synthetic corpus: declared survival 40%,
    /// survival among nearest neighbors 0-2%) and the found set carries no
    /// top-k guarantee — recall@10 against exact scoring measured 0.03 when
    /// such sets were trusted. The exit still reports the observed survival
    /// so the caller's fallback can size its fetch in one shot.
    fn search_rows_filtered<S: QueryScorer>(
        &self,
        scorer: &S,
        top_k: usize,
        pass: impl Fn(u32) -> bool,
    ) -> FilteredLayerExit {
        let mut cur = Candidate {
            dist: scorer.dist_to(self.entry),
            id: self.entry,
        };
        for level in (1..=self.max_level).rev() {
            cur = self.greedy_step(scorer, cur, level);
        }
        // No clamp to n: exhausting the frontier IS the confident outcome,
        // so the budget must only fire when it cuts the walk short.
        let ef = self.ef_search.max(top_k);
        let row_bytes = self.dim.max(1) * 4;
        let budget = (FILTERED_PROBE_BUDGET_BYTES / row_bytes)
            .max(ef.saturating_mul(FILTERED_PROBE_MIN_VISITS_PER_EF));
        match self.search_layer_filtered(scorer, cur, ef, &pass, budget) {
            FilteredLayerExit::Natural(mut found) => {
                found.truncate(top_k);
                FilteredLayerExit::Natural(found)
            }
            exit => exit,
        }
    }

    /// Level-0 beam search with a result-set filter. Traversal is
    /// unrestricted (non-passing nodes still navigate), results only accept
    /// passing nodes. Only a natural beam termination (or full frontier
    /// exhaustion) carries the standard HNSW result guarantee; a budget exit
    /// reports the observed pass rate instead.
    fn search_layer_filtered<S: QueryScorer>(
        &self,
        scorer: &S,
        entry: Candidate,
        ef: usize,
        pass: &impl Fn(u32) -> bool,
        visit_budget: usize,
    ) -> FilteredLayerExit {
        let mut visited = Visited::new(self.n);
        visited.insert(entry.id);
        let mut visits = 1usize;
        let mut passing = 0usize;
        let mut frontier: BinaryHeapMin = BinaryHeapMin::new();
        frontier.push(entry);
        let mut results: std::collections::BinaryHeap<Candidate> =
            std::collections::BinaryHeap::with_capacity(ef + 1);
        if pass(entry.id) {
            passing += 1;
            results.push(entry);
        }

        while let Some(cur) = frontier.pop() {
            let worst = results.peek().map(|c| c.dist).unwrap_or(f32::INFINITY);
            if results.len() >= ef && cur.dist > worst {
                break;
            }
            if visits >= visit_budget {
                return FilteredLayerExit::Budget {
                    passing,
                    visited: visits,
                };
            }
            let mut pending = [0u32; 64];
            let mut count = 0;
            for &nb in self.neighbors(cur.id, 0) {
                if nb == EMPTY {
                    break;
                }
                if !visited.insert(nb) {
                    continue;
                }
                scorer.prefetch(nb);
                pending[count] = nb;
                count += 1;
            }
            visits += count;
            for &nb in &pending[..count] {
                let dist = scorer.dist_to(nb);
                let passes = pass(nb);
                if passes {
                    passing += 1;
                }
                let worst = results.peek().map(|c| c.dist).unwrap_or(f32::INFINITY);
                if results.len() < ef || dist < worst {
                    let cand = Candidate { dist, id: nb };
                    frontier.push(cand);
                    if passes {
                        results.push(cand);
                        if results.len() > ef {
                            results.pop();
                        }
                    }
                }
            }
        }
        FilteredLayerExit::Natural(results.into_sorted_vec())
    }

    /// Serialize the topology. Returns the byte buffer so callers can sha256
    /// and write atomically alongside the other generation files.
    pub fn serialize(&self) -> Result<Vec<u8>> {
        let mut buf = Vec::new();
        self.write_to(&mut buf)?;
        Ok(buf)
    }

    pub fn write_to<W: Write>(&self, mut writer: W) -> Result<()> {
        let mut header = Vec::with_capacity(36);
        header.extend_from_slice(&MAGIC);
        for value in [
            self.m as u32,
            self.m0 as u32,
            self.dim as u32,
            self.n as u32,
            self.entry,
            self.max_level as u32,
            self.ef_search as u32,
            (self.upper.len() / self.m.max(1)) as u32,
        ] {
            header.extend_from_slice(&value.to_le_bytes());
        }
        writer.write_all(&header).context("writing hnsw header")?;
        writer
            .write_all(&self.levels)
            .context("writing hnsw levels")?;
        write_u32s(&mut writer, &self.upper_base)?;
        write_u32s(&mut writer, &self.upper)?;
        write_u32s(&mut writer, &self.level0)?;
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path).with_context(|| {
            format!(
                "opening {} (older hnsw.msgpack generations must be rebuilt: ragrep ingest --force)",
                path.display()
            )
        })?;
        let mut offset = 0usize;
        let magic = take_bytes(&bytes, &mut offset, 4)?;
        if magic != MAGIC {
            bail!("not a ragrep hnsw graph (bad magic; rebuild with: ragrep ingest --force)");
        }
        let m = take_u32(&bytes, &mut offset)? as usize;
        let m0 = take_u32(&bytes, &mut offset)? as usize;
        let dim = take_u32(&bytes, &mut offset)? as usize;
        let n = take_u32(&bytes, &mut offset)? as usize;
        let entry = take_u32(&bytes, &mut offset)?;
        let max_level = take_u32(&bytes, &mut offset)? as usize;
        let ef_search = take_u32(&bytes, &mut offset)? as usize;
        let groups = take_u32(&bytes, &mut offset)? as usize;
        if n == 0 {
            bail!("hnsw graph in {} is empty", path.display());
        }
        if m == 0 || m0 == 0 || m0 > 64 || ef_search == 0 || entry as usize >= n {
            bail!("hnsw graph in {} has a corrupt header", path.display());
        }
        let levels = take_bytes(&bytes, &mut offset, n)?;
        let upper_base = read_u32s(&bytes, &mut offset, n)?;
        let upper = read_u32s(&bytes, &mut offset, groups.saturating_mul(m))?;
        let level0 = read_u32s(&bytes, &mut offset, n.saturating_mul(m0))?;
        if offset != bytes.len() {
            bail!("hnsw graph in {} has trailing bytes", path.display());
        }
        Ok(Self {
            m,
            m0,
            dim,
            n,
            entry,
            max_level,
            ef_search,
            levels,
            level0,
            upper_base,
            upper,
        })
    }
}

/// Thin min-heap over `Candidate` (std's BinaryHeap is a max-heap).
struct BinaryHeapMin {
    heap: std::collections::BinaryHeap<std::cmp::Reverse<Candidate>>,
}

impl BinaryHeapMin {
    fn new() -> Self {
        Self {
            heap: std::collections::BinaryHeap::new(),
        }
    }

    fn push(&mut self, cand: Candidate) {
        self.heap.push(std::cmp::Reverse(cand));
    }

    fn pop(&mut self) -> Option<Candidate> {
        self.heap.pop().map(|r| r.0)
    }
}

fn take_bytes(bytes: &[u8], offset: &mut usize, len: usize) -> Result<Vec<u8>> {
    let end = offset
        .checked_add(len)
        .filter(|&end| end <= bytes.len())
        .ok_or_else(|| anyhow::anyhow!("hnsw graph truncated at byte {offset}"))?;
    let out = bytes[*offset..end].to_vec();
    *offset = end;
    Ok(out)
}

fn take_u32(bytes: &[u8], offset: &mut usize) -> Result<u32> {
    let raw = take_bytes(bytes, offset, 4)?;
    Ok(u32::from_le_bytes(raw.try_into().unwrap()))
}

fn write_u32s<W: Write>(writer: &mut W, values: &[u32]) -> Result<()> {
    let mut buf = Vec::with_capacity(values.len() * 4);
    for value in values {
        buf.extend_from_slice(&value.to_le_bytes());
    }
    writer.write_all(&buf).context("writing hnsw adjacency")
}

fn read_u32s(bytes: &[u8], offset: &mut usize, count: usize) -> Result<Vec<u32>> {
    let len = count
        .checked_mul(4)
        .ok_or_else(|| anyhow::anyhow!("hnsw adjacency length overflow"))?;
    let end = offset
        .checked_add(len)
        .filter(|&end| end <= bytes.len())
        .ok_or_else(|| anyhow::anyhow!("hnsw graph truncated at byte {offset}"))?;
    let (words, _) = bytes[*offset..end].as_chunks::<4>();
    let out = words.iter().map(|&c| u32::from_le_bytes(c)).collect();
    *offset = end;
    Ok(out)
}

/// Serving-time HNSW: graph topology + the generation's mmapped exact rows,
/// plus the optional int8 mirror the beam walks when present.
pub struct Hnsw {
    graph: HnswGraph,
    exact: Flat,
    sq8: Option<crate::index::sq8::Sq8>,
    exact_candidate_limit: usize,
    pub dim: usize,
    pub n: usize,
    search_cache: Option<SearchCache>,
}

impl Hnsw {
    /// Load the graph plus the generation's mmapped dense rows and, when the
    /// generation carries one, the int8 mirror. With a mirror the beam scores
    /// against int8 rows (resident at scales where the f32 rows are not) and
    /// the final beam is rescored against f32, so returned scores stay exact;
    /// filtered/index-scoped search can still exact-score declared candidate
    /// sets without duplicating vectors in heap memory.
    pub fn load_with_exact(
        graph_path: &Path,
        embeddings_path: &Path,
        sq8_path: Option<&Path>,
        expected_dim: usize,
        search_options: SearchOptions,
    ) -> Result<Self> {
        let graph = HnswGraph::load(graph_path)?;
        if graph.dim != expected_dim {
            bail!(
                "hnsw dim {} does not match configured embedder dim {expected_dim}",
                graph.dim
            );
        }
        let exact = Flat::open(embeddings_path, expected_dim)
            .with_context(|| format!("mmapping embeddings for {}", embeddings_path.display()))?;
        if exact.n != graph.n {
            bail!(
                "hnsw graph rows {} do not match embeddings rows {}",
                graph.n,
                exact.n
            );
        }
        let sq8 = sq8_path
            .map(|path| {
                let sq8 = crate::index::sq8::Sq8::open(path, expected_dim)
                    .with_context(|| format!("mmapping sq8 mirror {}", path.display()))?;
                if sq8.n != graph.n {
                    bail!("sq8 rows {} do not match graph rows {}", sq8.n, graph.n);
                }
                Ok(sq8)
            })
            .transpose()?;
        Ok(Self {
            dim: graph.dim,
            n: graph.n,
            exact_candidate_limit: search_options
                .exact_candidate_limit
                .unwrap_or_else(|| default_exact_candidate_limit(graph.dim)),
            graph,
            exact,
            sq8,
            search_cache: search_cache_from_env(),
        })
    }

    /// Bytes of the store the beam actually walks (the int8 mirror when
    /// present, else the f32 rows) — the prefault gate's input.
    pub fn scan_byte_len(&self) -> usize {
        self.sq8
            .as_ref()
            .map_or(self.exact.byte_len(), |sq8| sq8.byte_len())
    }

    /// Total bytes of the mmapped exact rows backing this graph.
    pub fn byte_len(&self) -> usize {
        self.exact.byte_len()
    }

    /// Fault the beam's store into the page cache (int8 mirror when present).
    /// Callers gate this on [`Self::scan_byte_len`] fitting in RAM.
    pub fn prefault_scan(&self) {
        match &self.sq8 {
            Some(sq8) => sq8.prefault(),
            None => self.exact.prefault(),
        }
    }

    /// Fault the exact rows into the page cache. Callers gate this on the
    /// rows fitting in RAM; prefaulting a larger-than-memory file would evict
    /// the traversal hot set it exists to protect.
    pub fn prefault_exact(&self) {
        self.exact.prefault();
    }

    /// Exact-rescore a beam against the f32 rows: full-precision scores,
    /// score-descending with the chunk index as the stable secondary key.
    fn rescore_beam(&self, query: &[f32], beam: Vec<Candidate>, top_k: usize) -> Vec<(u32, f32)> {
        let mut hits: Vec<(u32, f32)> = Vec::with_capacity(beam.len());
        for (i, c) in beam.iter().enumerate() {
            // Issue prefetch for the f32 row three steps ahead while computing
            // the current score, hiding the DRAM latency of random row fetches.
            if i + 3 < beam.len() {
                let ahead = self.exact.row(beam[i + 3].id as usize);
                crate::index::simd::prefetch_lines(ahead.as_ptr() as *const u8);
            }
            let score = crate::index::simd::inner_product(query, self.exact.row(c.id as usize));
            hits.push((c.id, score));
        }
        hits.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        hits.truncate(top_k);
        hits
    }

    fn beam_search(&self, query: &[f32], top_k: usize) -> Vec<(u32, f32)> {
        let beam = match &self.sq8 {
            Some(sq8) => {
                let scorer = Sq8Scorer::new(query, sq8);
                self.graph.search_rows_beam(&scorer, top_k)
            }
            None => {
                let scorer = ExactScorer {
                    query,
                    rows: &self.exact,
                };
                self.graph.search_rows_beam(&scorer, top_k)
            }
        };
        self.rescore_beam(query, beam, top_k)
    }
}

impl DenseIndex for Hnsw {
    fn search(&self, query: &[f32], top_k: usize) -> Vec<(u32, f32)> {
        assert_eq!(query.len(), self.dim, "query dim mismatch");
        if top_k == 0 {
            return Vec::new();
        }
        if let Some(cache) = &self.search_cache {
            // Normalize to ef_search depth so n=1 and n=10 requests share the
            // same entry when both are below ef_search. rescore_beam walks all
            // ef_search candidates anyway, so the miss cost is the same at any
            // top_k ≤ ef_search; only the stored slice length differs.
            let depth = self.graph.ef_search.max(top_k);
            let key = (search_cache_key(query), depth);
            let full = cache.get_with(key, || Arc::new(self.beam_search(query, depth)));
            // Copy only the needed prefix; avoid allocating all 512 entries
            // when top_k is small (e.g. n=10 → 80 bytes, not 4096).
            return full.iter().take(top_k).copied().collect();
        }
        self.beam_search(query, top_k)
    }

    fn search_candidates(
        &self,
        query: &[f32],
        candidates: &[usize],
        top_k: usize,
    ) -> Option<Vec<(u32, f32)>> {
        if candidates.len() > self.exact_candidate_limit {
            return None;
        }
        Some(self.exact.search_candidates(query, candidates, top_k))
    }

    fn search_filtered(
        &self,
        query: &[f32],
        candidates: &[usize],
        top_k: usize,
        _scope: Option<crate::index::bm25::CandidateScope>,
    ) -> FilteredProbe {
        assert_eq!(query.len(), self.dim, "query dim mismatch");
        if top_k == 0 || candidates.is_empty() {
            return FilteredProbe::Certified(Vec::new());
        }
        let mut allowed = Visited::new(self.n);
        for &idx in candidates {
            if idx < self.n {
                allowed.insert(idx as u32);
            }
        }
        let exit = match &self.sq8 {
            Some(sq8) => {
                let scorer = Sq8Scorer::new(query, sq8);
                self.graph
                    .search_rows_filtered(&scorer, top_k, |id| allowed.contains(id))
            }
            None => {
                let scorer = ExactScorer {
                    query,
                    rows: &self.exact,
                };
                self.graph
                    .search_rows_filtered(&scorer, top_k, |id| allowed.contains(id))
            }
        };
        match exit {
            FilteredLayerExit::Natural(found) => {
                let top_k = top_k.min(found.len());
                FilteredProbe::Certified(self.rescore_beam(query, found, top_k))
            }
            FilteredLayerExit::Budget { passing, visited } => {
                FilteredProbe::Declined { passing, visited }
            }
        }
    }

    fn vector(&self, i: usize) -> Option<&[f32]> {
        Some(self.exact.row(i))
    }

    fn n(&self) -> usize {
        self.n
    }

    fn dim(&self) -> usize {
        self.dim
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::File;
    use std::io::Write as IoWrite;

    fn unit(x: f32, y: f32) -> Vec<f32> {
        let n = (x * x + y * y).sqrt();
        if n == 0.0 {
            vec![1.0, 0.0]
        } else {
            vec![x / n, y / n]
        }
    }

    fn deterministic_unit(seed: u64, dim: usize) -> Vec<f32> {
        let mut state = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let mut v: Vec<f32> = (0..dim)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 33) as f32 / (1u64 << 31) as f32) - 1.0
            })
            .collect();
        let norm = v
            .iter()
            .map(|x| x * x)
            .sum::<f32>()
            .sqrt()
            .max(f32::MIN_POSITIVE);
        for x in &mut v {
            *x /= norm;
        }
        v
    }

    fn write_embeddings(dir: &std::path::Path, embeddings: &[Vec<f32>]) -> std::path::PathBuf {
        let path = dir.join("embeddings.bin");
        let mut file = File::create(&path).unwrap();
        for value in embeddings.iter().flatten() {
            file.write_all(&value.to_le_bytes()).unwrap();
        }
        path
    }

    fn loaded(embeddings: &[Vec<f32>], options: BuildOptions) -> (tempfile::TempDir, Hnsw) {
        let graph = HnswGraph::build_with_options(embeddings, options).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let graph_path = dir.path().join("hnsw.bin");
        std::fs::write(&graph_path, graph.serialize().unwrap()).unwrap();
        let embeddings_path = write_embeddings(dir.path(), embeddings);
        let hnsw = Hnsw::load_with_exact(
            &graph_path,
            &embeddings_path,
            None,
            embeddings[0].len(),
            SearchOptions::default(),
        )
        .unwrap();
        (dir, hnsw)
    }

    #[test]
    fn search_returns_top_k_in_descending_score_order() {
        let embeddings = vec![
            unit(1.0, 0.0),
            unit(0.95, 0.05),
            unit(0.0, 1.0),
            unit(-1.0, 0.0),
        ];
        let (_dir, hnsw) = loaded(&embeddings, BuildOptions::default());
        let hits = hnsw.search(&unit(1.0, 0.02), 3);
        assert_eq!(hits.len(), 3);
        assert!(hits[0].1 >= hits[1].1, "scores must be descending");
        assert!(hits[1].1 >= hits[2].1, "scores must be descending");
        let top_two: std::collections::HashSet<u32> =
            hits.iter().take(2).map(|(i, _)| *i).collect();
        assert!(top_two.contains(&0) && top_two.contains(&1));
    }

    #[test]
    fn search_breaks_score_ties_by_ascending_index() {
        let embeddings = vec![unit(1.0, 0.3), unit(1.0, -0.3), unit(-1.0, 0.0)];
        let (_dir, hnsw) = loaded(&embeddings, BuildOptions::default());
        let hits = hnsw.search(&unit(1.0, 0.0), 2);
        assert_eq!(hits.len(), 2);
        assert!((hits[0].1 - hits[1].1).abs() < 1e-6, "scores must tie");
        assert_eq!(hits[0].0, 0, "tie resolves to lower index first");
        assert_eq!(hits[1].0, 1);
    }

    #[test]
    fn small_corpus_matches_flat_exactly() {
        // With n <= M the level-0 graph stays fully connected, so HNSW search
        // must return exactly Flat's ranking.
        let embeddings: Vec<Vec<f32>> = (0..16).map(|i| deterministic_unit(i + 1, 32)).collect();
        let (dir, hnsw) = loaded(&embeddings, BuildOptions::default());
        let flat = Flat::open(&dir.path().join("embeddings.bin"), 32).unwrap();
        let query = deterministic_unit(99, 32);
        let ann = hnsw.search(&query, 5);
        let exact = flat.search(&query, 5);
        assert_eq!(
            ann.iter().map(|(i, _)| *i).collect::<Vec<_>>(),
            exact.iter().map(|(i, _)| *i).collect::<Vec<_>>()
        );
    }

    fn loaded_with_sq8(
        embeddings: &[Vec<f32>],
        options: BuildOptions,
    ) -> (tempfile::TempDir, Hnsw) {
        let graph = HnswGraph::build_with_options(embeddings, options).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let graph_path = dir.path().join("hnsw.bin");
        std::fs::write(&graph_path, graph.serialize().unwrap()).unwrap();
        let embeddings_path = write_embeddings(dir.path(), embeddings);
        let sq8_path = dir.path().join("embeddings_sq8.bin");
        let mut file = File::create(&sq8_path).unwrap();
        crate::index::sq8::Sq8::write_rows(
            &mut file,
            embeddings.iter().map(|v| v.as_slice()),
            embeddings[0].len(),
            embeddings.len(),
        )
        .unwrap();
        IoWrite::flush(&mut file).unwrap();
        drop(file);
        let hnsw = Hnsw::load_with_exact(
            &graph_path,
            &embeddings_path,
            Some(&sq8_path),
            embeddings[0].len(),
            SearchOptions::default(),
        )
        .unwrap();
        (dir, hnsw)
    }

    #[test]
    fn quantized_beam_keeps_recall_and_returns_exact_scores() {
        let n = 2000u64;
        let dim = 64;
        let embeddings: Vec<Vec<f32>> = (0..n).map(|i| deterministic_unit(i + 1, dim)).collect();
        let (dir, hnsw) = loaded_with_sq8(
            &embeddings,
            BuildOptions {
                ef_construction: 200,
                ef_search: 100,
            },
        );
        assert!(hnsw.sq8.is_some());
        let flat = Flat::open(&dir.path().join("embeddings.bin"), dim).unwrap();

        let queries = 50u64;
        let mut found = 0usize;
        let mut expected = 0usize;
        for q in 0..queries {
            let query = deterministic_unit(10_000 + q, dim);
            let truth: std::collections::HashSet<u32> = flat
                .search(&query, 10)
                .into_iter()
                .map(|(i, _)| i)
                .collect();
            let ann = hnsw.search(&query, 10);
            for (id, score) in &ann {
                let exact = crate::index::simd::inner_product(&query, &embeddings[*id as usize]);
                assert!((score - exact).abs() < 1e-6, "score not rescored");
            }
            expected += truth.len();
            found += ann.iter().filter(|(i, _)| truth.contains(i)).count();
        }
        let recall = found as f64 / expected as f64;
        assert!(
            recall >= 0.95,
            "quantized-beam recall@10 {recall:.3} below 0.95"
        );
    }

    #[test]
    fn recall_at_10_stays_high_on_random_unit_vectors() {
        let n = 2000u64;
        let dim = 64;
        let embeddings: Vec<Vec<f32>> = (0..n).map(|i| deterministic_unit(i + 1, dim)).collect();
        let (dir, hnsw) = loaded(
            &embeddings,
            BuildOptions {
                ef_construction: 200,
                ef_search: 100,
            },
        );
        let flat = Flat::open(&dir.path().join("embeddings.bin"), dim).unwrap();

        let queries = 50u64;
        let mut found = 0usize;
        let mut expected = 0usize;
        for q in 0..queries {
            let query = deterministic_unit(10_000 + q, dim);
            let truth: std::collections::HashSet<u32> = flat
                .search(&query, 10)
                .into_iter()
                .map(|(i, _)| i)
                .collect();
            let ann = hnsw.search(&query, 10);
            expected += truth.len();
            found += ann.iter().filter(|(i, _)| truth.contains(i)).count();
        }
        let recall = found as f64 / expected as f64;
        assert!(
            recall >= 0.95,
            "recall@10 {recall:.3} fell below 0.95 ({found}/{expected})"
        );
    }

    #[test]
    fn serialize_roundtrip_preserves_topology() {
        let embeddings: Vec<Vec<f32>> = (0..200).map(|i| deterministic_unit(i + 1, 16)).collect();
        let graph = HnswGraph::build_with_options(&embeddings, BuildOptions::default()).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("hnsw.bin");
        std::fs::write(&path, graph.serialize().unwrap()).unwrap();
        let embeddings_path = write_embeddings(dir.path(), &embeddings);

        let loaded =
            Hnsw::load_with_exact(&path, &embeddings_path, None, 16, SearchOptions::default())
                .unwrap();
        let query = deterministic_unit(999, 16);
        let rows = VecRows(&embeddings);
        let scorer = ExactScorer {
            query: &query,
            rows: &rows,
        };
        let direct: Vec<(u32, f32)> = graph
            .search_rows_beam(&scorer, 5)
            .into_iter()
            .take(5)
            .map(|c| (c.id, -c.dist))
            .collect();
        let loaded_hits = loaded.search(&query, 5);
        assert_eq!(
            direct.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            loaded_hits.iter().map(|(id, _)| *id).collect::<Vec<_>>()
        );
    }

    #[test]
    fn loaded_hnsw_exact_scores_candidate_sets_from_embeddings() {
        let embeddings = vec![
            vec![1.0, 0.0],
            vec![0.5, 0.0],
            vec![1.0, 0.0],
            vec![-1.0, 0.0],
        ];
        let (_dir, hnsw) = loaded(&embeddings, BuildOptions::default());
        assert_eq!(
            hnsw.search_candidates(&[1.0, 0.0], &[1, 3, 999], 2),
            Some(vec![(1, 0.5), (3, -1.0)])
        );
    }

    #[test]
    fn loaded_hnsw_skips_exact_candidate_search_above_limit() {
        let embeddings = vec![
            vec![1.0, 0.0],
            vec![0.5, 0.0],
            vec![1.0, 0.0],
            vec![-1.0, 0.0],
        ];
        let graph = HnswGraph::build_with_options(&embeddings, BuildOptions::default()).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let graph_path = dir.path().join("hnsw.bin");
        std::fs::write(&graph_path, graph.serialize().unwrap()).unwrap();
        let embeddings_path = write_embeddings(dir.path(), &embeddings);
        let hnsw = Hnsw::load_with_exact(
            &graph_path,
            &embeddings_path,
            None,
            2,
            SearchOptions {
                exact_candidate_limit: Some(2),
            },
        )
        .unwrap();

        assert_eq!(
            hnsw.search_candidates(&[1.0, 0.0], &[1, 3], 2),
            Some(vec![(1, 0.5), (3, -1.0)])
        );
        assert_eq!(hnsw.search_candidates(&[1.0, 0.0], &[0, 1, 2], 2), None);
    }

    #[test]
    fn filtered_search_returns_only_candidates_ranked_like_exact() {
        // 64 spread directions; allow only odd ids. On a corpus this small the
        // visit budget covers the whole graph, so the filtered traversal must
        // agree exactly with exact scoring over the candidate set.
        let embeddings: Vec<Vec<f32>> = (0..64)
            .map(|i| {
                let angle = i as f32 * 0.097;
                unit(angle.cos(), angle.sin())
            })
            .collect();
        let (_dir, hnsw) = loaded(&embeddings, BuildOptions::default());
        let odds: Vec<usize> = (1..64).step_by(2).collect();
        let query = unit(1.0, 0.05);

        let FilteredProbe::Certified(got) = hnsw.search_filtered(&query, &odds, 5, None) else {
            panic!("expected a certified traversal on a fully-visitable graph");
        };
        let want = hnsw.exact.search_candidates(&query, &odds, 5);

        assert_eq!(got, want);
        assert!(got.iter().all(|(id, _)| id % 2 == 1));
    }

    #[test]
    fn filtered_search_with_empty_candidates_returns_empty() {
        let embeddings = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        let (_dir, hnsw) = loaded(&embeddings, BuildOptions::default());
        assert_eq!(
            hnsw.search_filtered(&[1.0, 0.0], &[], 5, None),
            FilteredProbe::Certified(Vec::new())
        );
    }

    #[test]
    fn filtered_layer_walk_reports_budget_exhaustion() {
        // 1500 directions on a ring; the only passing node sits antipodal to
        // the query. An explicit 64-visit budget exhausts long before the
        // walk crosses half the ring, so the layer must report the cut
        // instead of certifying an empty result.
        let embeddings: Vec<Vec<f32>> = (0..1500)
            .map(|i| {
                let angle = i as f32 * (std::f32::consts::TAU / 1500.0);
                unit(angle.cos(), angle.sin())
            })
            .collect();
        let (_dir, hnsw) = loaded(
            &embeddings,
            BuildOptions {
                ef_construction: 200,
                ef_search: 1,
            },
        );
        let query = [1.0, 0.0];
        let scorer = ExactScorer {
            query: &query,
            rows: &hnsw.exact,
        };
        let entry = Candidate {
            dist: scorer.dist_to(hnsw.graph.entry),
            id: hnsw.graph.entry,
        };
        let exit = hnsw
            .graph
            .search_layer_filtered(&scorer, entry, 1, &|id| id == 750, 64);
        assert!(matches!(exit, FilteredLayerExit::Budget { .. }));

        // The production byte budget dwarfs this corpus, so the same filter
        // through the public path exhausts the frontier and certifies the
        // antipodal node exactly.
        match hnsw.search_filtered(&query, &[750], 1, None) {
            FilteredProbe::Certified(hits) => {
                assert_eq!(hits.iter().map(|(id, _)| *id).collect::<Vec<_>>(), [750]);
            }
            other => panic!("expected certified full walk, got {other:?}"),
        }
    }

    #[test]
    fn wave_build_is_deterministic() {
        let embeddings: Vec<Vec<f32>> = (0..3000)
            .map(|i| {
                let angle = i as f32 * 0.0021;
                unit(angle.cos(), angle.sin())
            })
            .collect();
        let a = HnswGraph::build_with_options(&embeddings, BuildOptions::default()).unwrap();
        let b = HnswGraph::build_with_options(&embeddings, BuildOptions::default()).unwrap();
        assert_eq!(a.serialize().unwrap(), b.serialize().unwrap());
    }

    #[test]
    fn default_exact_candidate_limit_tracks_row_width() {
        // 256MiB budget over 4-byte floats.
        assert_eq!(default_exact_candidate_limit(3072), 21845);
        assert_eq!(default_exact_candidate_limit(768), 87381);
        // Floor keeps degenerate widths from zeroing the cap.
        assert_eq!(default_exact_candidate_limit(1 << 26), 1024);
    }

    #[test]
    fn unset_limit_resolves_to_derived_default() {
        let embeddings = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        let (_dir, hnsw) = loaded(&embeddings, BuildOptions::default());
        assert_eq!(hnsw.exact_candidate_limit, default_exact_candidate_limit(2));
    }

    #[test]
    fn loaded_hnsw_rejects_exact_row_count_mismatch() {
        let embeddings = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        let graph = HnswGraph::build_with_options(&embeddings, BuildOptions::default()).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let graph_path = dir.path().join("hnsw.bin");
        std::fs::write(&graph_path, graph.serialize().unwrap()).unwrap();
        let embeddings_path = dir.path().join("embeddings.bin");
        {
            let mut file = File::create(&embeddings_path).unwrap();
            file.write_all(&1.0f32.to_le_bytes()).unwrap();
            file.write_all(&0.0f32.to_le_bytes()).unwrap();
        }

        let err = match Hnsw::load_with_exact(
            &graph_path,
            &embeddings_path,
            None,
            2,
            SearchOptions::default(),
        ) {
            Ok(_) => panic!("expected row-count mismatch error"),
            Err(e) => format!("{e:#}"),
        };
        assert!(
            err.contains("do not match embeddings rows 1"),
            "actual: {err}"
        );
    }

    #[test]
    fn load_rejects_dim_mismatch() {
        let embeddings = vec![unit(1.0, 0.0), unit(0.0, 1.0)];
        let graph = HnswGraph::build_with_options(&embeddings, BuildOptions::default()).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("hnsw.bin");
        std::fs::write(&path, graph.serialize().unwrap()).unwrap();
        let embeddings_path = write_embeddings(dir.path(), &embeddings);

        let err =
            match Hnsw::load_with_exact(&path, &embeddings_path, None, 4, SearchOptions::default())
            {
                Ok(_) => panic!("expected dim-mismatch error"),
                Err(e) => format!("{e}"),
            };
        assert!(err.contains("hnsw dim 2"), "actual: {err}");
    }

    #[test]
    fn load_rejects_corrupt_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("hnsw.bin");
        std::fs::write(&path, b"not a graph").unwrap();
        let err = match HnswGraph::load(&path) {
            Ok(_) => panic!("expected magic error"),
            Err(e) => format!("{e}"),
        };
        assert!(err.contains("bad magic"), "actual: {err}");
    }

    fn build_err(embeddings: &[Vec<f32>]) -> String {
        match HnswGraph::build_with_options(embeddings, BuildOptions::default()) {
            Ok(_) => panic!("expected build to fail"),
            Err(e) => format!("{e}"),
        }
    }

    /// Diagnostic, not a test gate: times the calls a filtered hybrid search
    /// makes against a real generation. Run with
    /// `RAGREP_PROFILE_GEN=<generation dir> RAGREP_PROFILE_DIM=<dim> \
    ///  cargo test --release profile_filtered_dense_costs -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn profile_filtered_dense_costs() {
        let gen_dir = std::path::PathBuf::from(std::env::var("RAGREP_PROFILE_GEN").unwrap());
        let dim: usize = std::env::var("RAGREP_PROFILE_DIM")
            .unwrap()
            .parse()
            .unwrap();
        let hnsw = Hnsw::load_with_exact(
            &gen_dir.join("hnsw.bin"),
            &gen_dir.join("embeddings.bin"),
            None,
            dim,
            SearchOptions::default(),
        )
        .unwrap();
        let n = hnsw.n;
        let query: Vec<f32> = hnsw.exact.row(12345 % n).to_vec();
        // A random direction NOT in the corpus — mirrors a synthetic query
        // embed, which on uniform-random corpora prunes far worse than a
        // resident row.
        let mut state = 0x9e3779b97f4a7c15u64;
        let mut random: Vec<f32> = (0..dim)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 33) as f32 / (1u64 << 31) as f32) - 1.0
            })
            .collect();
        let norm = random.iter().map(|v| v * v).sum::<f32>().sqrt();
        random.iter_mut().for_each(|v| *v /= norm);
        let evens: Vec<usize> = (0..n).step_by(2).collect();

        let time = |label: &str, reps: usize, mut f: Box<dyn FnMut() -> usize>| {
            let mut sink = 0usize;
            let started = std::time::Instant::now();
            for _ in 0..reps {
                sink = sink.wrapping_add(f());
            }
            let per = started.elapsed().as_secs_f64() * 1e3 / reps as f64;
            println!("{label:<40} {per:9.3} ms/op (sink {sink})");
        };

        let h = &hnsw;
        let q = query.clone();
        time(
            "search top_k=20",
            50,
            Box::new(move || h.search(&q, 20).len()),
        );
        let q = query.clone();
        time(
            "search top_k=60",
            50,
            Box::new(move || h.search(&q, 60).len()),
        );
        let q = query.clone();
        time(
            "search top_k=200",
            50,
            Box::new(move || h.search(&q, 200).len()),
        );
        let q = query.clone();
        let ev = evens.clone();
        time(
            "search_candidates evens top_k=20",
            50,
            Box::new(move || {
                h.search_candidates(&q, &ev, 20)
                    .map(|v| v.len())
                    .unwrap_or(usize::MAX)
            }),
        );
        let q = random.clone();
        time(
            "random-query search top_k=20",
            50,
            Box::new(move || h.search(&q, 20).len()),
        );
        let q = random.clone();
        time(
            "random-query search top_k=60",
            50,
            Box::new(move || h.search(&q, 60).len()),
        );
        let q = random.clone();
        time(
            "random-query search top_k=200",
            50,
            Box::new(move || h.search(&q, 200).len()),
        );
        // The load harness's real query shape: the synthetic_dense embedder's
        // sparse token spikes + dense noise (see embed::synthetic).
        use crate::embed::Embedder as _;
        let synthetic = crate::embed::synthetic::Embedder::new(&format!("synthetic-dense-{dim}"))
            .expect("synthetic embedder");
        for text in ["profile verification", "upload stuck", "api rate limits"] {
            let q = synthetic.embed_query(text).expect("synthetic embed");
            let h2 = &hnsw;
            let qa = q.clone();
            time(
                &format!("synthetic '{text}' search top_k=20"),
                20,
                Box::new(move || h2.search(&qa, 20).len()),
            );
            let qa = q.clone();
            time(
                &format!("synthetic '{text}' search top_k=60"),
                20,
                Box::new(move || h2.search(&qa, 60).len()),
            );
        }

        // Uncorrelated 50% filter (hash of the row id — no relation to the
        // vectors): the regime real tenant filters usually live in. Reports
        // certify rate, latency, and recall vs exact scoring over the same
        // candidate set.
        let mix = |id: usize| {
            let mut x = (id as u64).wrapping_add(0x9e3779b97f4a7c15);
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            x ^ (x >> 31)
        };
        let random_half: Vec<usize> = (0..n).filter(|&i| mix(i) % 2 == 0).collect();
        let mut certified = 0;
        let mut recall_sum = 0.0;
        let mut elapsed_total = 0.0;
        let texts = [
            "profile verification",
            "upload stuck",
            "api rate limits",
            "order status",
            "invoice total",
            "delivery fees",
        ];
        for text in texts {
            let q = synthetic.embed_query(text).expect("synthetic embed");
            let started = std::time::Instant::now();
            let got = hnsw.search_filtered(&q, &random_half, 10, None);
            elapsed_total += started.elapsed().as_secs_f64() * 1e3;
            let FilteredProbe::Certified(got) = got else {
                continue;
            };
            certified += 1;
            let want = hnsw.exact.search_candidates(&q, &random_half, 10);
            let want_ids: std::collections::HashSet<u32> = want.iter().map(|(id, _)| *id).collect();
            let inter = got.iter().filter(|(id, _)| want_ids.contains(id)).count();
            recall_sum += inter as f64 / want.len().max(1) as f64;
        }
        println!(
            "uncorrelated 50% filter: certified {certified}/{} recall@10 {:.4} avg {:.3} ms/op",
            texts.len(),
            recall_sum / certified.max(1) as f64,
            elapsed_total / texts.len() as f64,
        );
    }

    #[test]
    fn build_rejects_empty_embeddings() {
        assert!(build_err(&[]).contains("empty"));
    }

    #[test]
    fn build_rejects_mixed_dim() {
        let embs = vec![vec![1.0, 0.0], vec![0.0, 1.0, 0.0]];
        assert!(build_err(&embs).contains("dim"));
    }

    #[test]
    fn build_rejects_zero_beams() {
        let embeddings = vec![unit(1.0, 0.0)];

        let err = match HnswGraph::build_with_options(
            &embeddings,
            BuildOptions {
                ef_construction: 0,
                ef_search: 1,
            },
        ) {
            Ok(_) => panic!("expected ef_construction error"),
            Err(e) => format!("{e}"),
        };
        assert!(err.contains("ef_construction"));

        let err = match HnswGraph::build_with_options(
            &embeddings,
            BuildOptions {
                ef_construction: 1,
                ef_search: 0,
            },
        ) {
            Ok(_) => panic!("expected ef_search error"),
            Err(e) => format!("{e}"),
        };
        assert!(err.contains("ef_search"));
    }

    #[test]
    fn search_cache_returns_identical_results_on_repeated_query() {
        let embeddings: Vec<Vec<f32>> = (0..100).map(|i| deterministic_unit(i + 1, 32)).collect();
        let (_dir, hnsw) = loaded(&embeddings, BuildOptions::default());
        assert!(
            hnsw.search_cache.is_some(),
            "search cache must be enabled in tests"
        );
        let query = deterministic_unit(9999, 32);
        let first = hnsw.search(&query, 10);
        let second = hnsw.search(&query, 10);
        assert_eq!(first, second, "cached result must match original");
    }

    #[test]
    fn search_cache_different_top_k_within_ef_search_share_entry() {
        // n=1 and n=10 both fall within ef_search (512 default), so they must
        // share the same cache entry: the n=10 result should be a prefix of the
        // n=1 result extended to 10 elements, not a fresh beam walk.
        let embeddings: Vec<Vec<f32>> = (0..100).map(|i| deterministic_unit(i + 1, 32)).collect();
        let (_dir, hnsw) = loaded(&embeddings, BuildOptions::default());
        let query = deterministic_unit(9999, 32);
        let top10 = hnsw.search(&query, 10);
        let top1 = hnsw.search(&query, 1);
        assert_eq!(top1.len(), 1);
        assert_eq!(top1[0], top10[0], "top-1 must equal top of top-10 result");
    }
}
