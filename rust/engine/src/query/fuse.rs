//! Reciprocal rank fusion of hit lists from separate engine instances.

use std::collections::HashMap;

use super::Hit;

/// One record after fusion.
#[derive(Debug, Clone)]
pub struct Fused {
    /// The record's hit at its best rank; on equal ranks, the earlier list's.
    pub hit: Hit,
    /// Sum of `1 / (k + rank)` over the lists that hold the record.
    pub score: f32,
    /// The record's 1-based rank in each input list, `None` where absent.
    pub ranks: Vec<Option<usize>>,
}

/// Fuse ranked hit lists by record (`index_id`, `record_id`). A record's rank
/// in a list counts distinct records, so a second chunk of a record already
/// seen does not push later records down. Output is ordered by score
/// descending, then best rank, then first appearance.
pub fn rrf(lists: Vec<Vec<Hit>>, k: usize) -> Vec<Fused> {
    let width = lists.len();
    let mut rows: Vec<(Fused, usize)> = Vec::new();
    let mut slots: HashMap<(String, String), usize> = HashMap::new();
    for (list, hits) in lists.into_iter().enumerate() {
        let mut rank = 0;
        for hit in hits {
            let key = (hit.result.index_id.clone(), hit.result.record_id.clone());
            let slot = match slots.get(&key) {
                Some(&slot) => slot,
                None => {
                    slots.insert(key, rows.len());
                    let entry = Fused {
                        hit: hit.clone(),
                        score: 0.0,
                        ranks: vec![None; width],
                    };
                    rows.push((entry, usize::MAX));
                    rows.len() - 1
                }
            };
            let (entry, best) = &mut rows[slot];
            if entry.ranks[list].is_some() {
                continue;
            }
            rank += 1;
            entry.ranks[list] = Some(rank);
            entry.score += 1.0 / (k + rank) as f32;
            if rank < *best {
                *best = rank;
                entry.hit = hit;
            }
        }
    }
    // Stable: equal score and best rank keep first-appearance order.
    rows.sort_by(|(a, a_best), (b, b_best)| b.score.total_cmp(&a.score).then(a_best.cmp(b_best)));
    rows.into_iter().map(|(entry, _)| entry).collect()
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::models::SearchResult;

    fn hit(index_id: &str, record_id: &str, chunk: usize) -> Hit {
        Hit {
            rank: 0,
            order_key: chunk,
            sort_score: 0.0,
            result: SearchResult {
                chunk_id: format!("{index_id}:{record_id}:{chunk}"),
                content: String::new(),
                title: String::new(),
                index_id: index_id.into(),
                record_id: record_id.into(),
                metadata: BTreeMap::new(),
                dense_score: 0.0,
                bm25_score: 0.0,
                rrf_score: 0.0,
                rerank_score: 0.0,
                modality: crate::models::Modality::Text,
                asset: None,
            },
        }
    }

    fn ids(fused: &[Fused]) -> Vec<String> {
        fused
            .iter()
            .map(|f| format!("{}/{}", f.hit.result.index_id, f.hit.result.record_id))
            .collect()
    }

    #[test]
    fn record_in_both_lists_outranks_records_in_one() {
        let fused = rrf(
            vec![
                vec![hit("notes", "a", 0), hit("notes", "b", 1)],
                vec![hit("notes", "b", 7), hit("links", "c", 0)],
            ],
            60,
        );
        assert_eq!(ids(&fused), ["notes/b", "notes/a", "links/c"]);
        assert_eq!(fused[0].ranks, [Some(2), Some(1)]);
        assert!((fused[0].score - (1.0 / 62.0 + 1.0 / 61.0)).abs() < 1e-6);
        assert_eq!(fused[0].hit.order_key, 7, "best hit is the rank-1 one");
        assert_eq!(fused[1].ranks, [Some(1), None]);
        assert_eq!(fused[2].ranks, [None, Some(2)]);
    }

    #[test]
    fn key_includes_index_id() {
        let fused = rrf(
            vec![vec![hit("notes", "1", 0)], vec![hit("links", "1", 0)]],
            60,
        );
        assert_eq!(ids(&fused), ["notes/1", "links/1"]);
    }

    #[test]
    fn ties_break_by_best_rank_then_first_appearance() {
        let fused = rrf(
            vec![
                vec![hit("x", "a", 0), hit("x", "b", 0)],
                vec![hit("x", "b", 1), hit("x", "a", 1)],
                vec![hit("x", "c", 0)],
            ],
            0,
        );
        // a and b both score 1/1 + 1/2; c scores 1/1 alone.
        assert_eq!(ids(&fused), ["x/a", "x/b", "x/c"]);
        assert_eq!(fused[0].hit.order_key, 0);
        assert_eq!(fused[1].hit.order_key, 1);
    }

    #[test]
    fn k_shifts_one_strong_rank_against_two_weak_ranks() {
        let lists = || {
            vec![
                vec![hit("x", "solo", 0), hit("x", "pair", 0)],
                vec![hit("x", "other", 0), hit("x", "pair", 1)],
            ]
        };
        // k=0: pair's 1/2 + 1/2 ties solo's and other's 1/1, and loses on best rank.
        assert_eq!(ids(&rrf(lists(), 0))[..2], ["x/solo", "x/other"]);
        // k=60: pair 2/62 beats solo 1/61.
        assert_eq!(ids(&rrf(lists(), 60))[0], "x/pair");
    }

    #[test]
    fn repeated_chunks_of_a_record_take_one_rank() {
        let fused = rrf(
            vec![vec![hit("x", "a", 0), hit("x", "a", 1), hit("x", "b", 2)]],
            60,
        );
        assert_eq!(ids(&fused), ["x/a", "x/b"]);
        assert_eq!(fused[0].hit.order_key, 0);
        assert_eq!(fused[1].ranks, [Some(2)]);
    }

    #[test]
    fn order_is_stable_across_runs() {
        let lists = || {
            (0..20)
                .map(|list| {
                    (0..10)
                        .map(|i| hit("x", &((i * 7 + list) % 13).to_string(), i))
                        .collect()
                })
                .collect::<Vec<Vec<Hit>>>()
        };
        let first = ids(&rrf(lists(), 60));
        for _ in 0..5 {
            assert_eq!(ids(&rrf(lists(), 60)), first);
        }
        assert!(rrf(Vec::new(), 60).is_empty());
    }
}
