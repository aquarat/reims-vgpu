//! Observed task map/unmap notices, not a complete ledger of guest PTEs.
//!
//! # What the notices establish
//!
//! The packet's address and length come from the same mapping getters the guest
//! applies to its page table. The interval is exact, but observation of its
//! lifetime is incomplete: the arm64 guest writes its PTEs directly without a
//! map packet, and its serialized-resource heap requests unmap notices explicitly.
//! A range absent from this ledger is therefore not known to be absent from the
//! guest's page table. Even repeated unmaps can have an unannounced map between
//! them. See [`crate::protocol::fifo::MapMemoryCommand`].
//!
//! An unpaired unmap is counted, not a finding. This ledger cannot establish a
//! double teardown from two unmap packets alone. Where a map was observed, its
//! extent can still be compared against a later notice. A sub-page map length
//! is named separately because the guest allocator ignores such an extent.
//!
//! # Observation, not authorization
//!
//! Every verdict contributes its own `store_routes` count, including consistent
//! pairings and unpaired unmaps. Fail lines are deduplicated on top of those
//! counts. Neither silence nor zero consistent pairings means there were no
//! notices; a guest using only unmap notices will have only the unpaired count.
//! Nothing reads the audit to select mapping behavior. Task-view retirement
//! must run even when the ledger never saw a map for that interval.

use std::collections::BTreeMap;

/// The guest page size the audit reasons in.
///
/// Taken as a parameter rather than assumed: this device serves both a 4 KiB and
/// a 16 KiB guest, and the sub-page rule is about the guest's own allocator, not
/// about the host's.
pub type PageSize = u64;

/// What a map or unmap packet did to a task's interval set.
///
/// Only observed maps enter the set. An unmap without one is an incomplete
/// observation, not a disagreement with the guest's page-table lifetime.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MapAudit {
    /// The packet is consistent with everything seen for this task.
    Consistent,
    /// A map whose range intersects one already mapped and not released.
    ///
    /// Two live mappings over one guest page means one `deallocate` clears a PTE
    /// the other still believes in.
    OverlapsLive { gva: u64, len: u64 },
    /// An unmap with no preceding map *notice* in the ledger. The legacy name
    /// and census slug describe the ledger, not whether the guest mapped it.
    UnmapOfUnmapped,
    /// An unmap at an address that is mapped, but with a different length.
    ///
    /// The guest walks `len` pages from `gva`; a longer unmap clears PTEs beyond
    /// what was mapped and a shorter one leaves a node non-empty that the
    /// mapping side expected to collapse.
    LengthMismatch { mapped_len: u64 },
    /// A length below one guest page, which the guest's allocator ignores.
    SubPage { len: u64 },
    /// Tracking for this task was abandoned because the live set exceeded
    /// [`MapIntervals::MAX_LIVE`].
    ///
    /// Reported rather than dropped silently: once this fires, a later
    /// [`Self::Consistent`] for the task means nothing, and a reader must not
    /// take the absence of findings as evidence.
    TrackingAbandoned,
}

impl MapAudit {
    /// Whether this reading is a disagreement worth reporting.
    pub fn is_finding(self) -> bool {
        !matches!(self, Self::Consistent | Self::UnmapOfUnmapped)
    }

    /// A stable name for this verdict, used both as the fail-channel reason and
    /// as the `store_routes` counter.
    ///
    /// One spelling on purpose. The fail line is emitted only for a finding and
    /// deduped on top of that, while the counter is bumped for every verdict —
    /// so the two say different things about the same reading and a second
    /// spelling would let them drift apart silently.
    pub fn slug(self) -> &'static str {
        match self {
            Self::Consistent => "map_audit_consistent",
            Self::OverlapsLive { .. } => "map_audit_overlaps_live",
            Self::UnmapOfUnmapped => "map_audit_unmap_of_unmapped",
            Self::LengthMismatch { .. } => "map_audit_length_mismatch",
            Self::SubPage { .. } => "map_audit_sub_page",
            Self::TrackingAbandoned => "map_audit_tracking_abandoned",
        }
    }
}

/// One task's live guest-VA mappings, keyed by start address.
///
/// The bound is declared and its exhaustion is a reported state rather than a
/// silent drop — see [`MapAudit::TrackingAbandoned`]. It is generous because a
/// live mapping set is proportional to what the guest is actually using, and
/// exceeding it is itself worth knowing about.
#[derive(Clone, Debug, Default)]
pub struct MapIntervals {
    live: BTreeMap<u64, u64>,
    abandoned: bool,
}

impl MapIntervals {
    /// The most live mappings one task may hold before the audit stops tracking.
    pub const MAX_LIVE: usize = 1 << 16;

    pub const fn new() -> Self {
        Self {
            live: BTreeMap::new(),
            abandoned: false,
        }
    }

    /// How many mappings this task currently holds.
    pub fn live_count(&self) -> usize {
        self.live.len()
    }

    /// Record a `MapMemory2` and say whether it disagrees with what is live.
    pub fn map(&mut self, gva: u64, len: u64, page_size: PageSize) -> MapAudit {
        if self.abandoned {
            return MapAudit::TrackingAbandoned;
        }
        if len < page_size {
            // Recorded anyway: the guest's allocator ignored it, so a later
            // unmap of the same range is the interesting event and it needs
            // this entry to be recognised as such.
            self.insert(gva, len);
            return MapAudit::SubPage { len };
        }
        if let Some((o_gva, o_len)) = self.first_overlap(gva, len) {
            // Still recorded, replacing the old extent, because the guest's tree
            // now reflects this map whatever we think of it. Refusing to track
            // it would turn one finding into a cascade of unmap-of-unmapped.
            self.insert(gva, len);
            return MapAudit::OverlapsLive {
                gva: o_gva,
                len: o_len,
            };
        }
        self.insert(gva, len);
        if self.live.len() > Self::MAX_LIVE {
            self.abandoned = true;
            self.live.clear();
            return MapAudit::TrackingAbandoned;
        }
        MapAudit::Consistent
    }

    /// Record an `UnmapMemory` and say whether it disagrees with what is live.
    pub fn unmap(&mut self, gva: u64, len: u64) -> MapAudit {
        if self.abandoned {
            return MapAudit::TrackingAbandoned;
        }
        match self.live.remove(&gva) {
            None => MapAudit::UnmapOfUnmapped,
            Some(mapped_len) if mapped_len != len => MapAudit::LengthMismatch { mapped_len },
            Some(_) => MapAudit::Consistent,
        }
    }

    /// Drop everything for a task the guest deleted.
    ///
    /// A task's whole address space goes with it, so the mappings that were live
    /// are not leaks and must not be reported as such when the id is reused.
    pub fn clear(&mut self) {
        self.live.clear();
        self.abandoned = false;
    }

    fn insert(&mut self, gva: u64, len: u64) {
        self.live.insert(gva, len);
    }

    /// The first live mapping intersecting `[gva, gva+len)`, if any.
    ///
    /// Checks the nearest mapping at or below `gva` and then walks forward from
    /// `gva`, which is sufficient because the ranges are half-open and stored by
    /// start: anything intersecting either starts before `gva` and reaches into
    /// it, or starts within it.
    fn first_overlap(&self, gva: u64, len: u64) -> Option<(u64, u64)> {
        let end = gva.saturating_add(len);
        if let Some((&p_gva, &p_len)) = self.live.range(..=gva).next_back() {
            if p_gva.saturating_add(p_len) > gva {
                return Some((p_gva, p_len));
            }
        }
        self.live
            .range(gva..end)
            .next()
            .map(|(&g, &l)| (g, l))
            .filter(|_| len != 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAGE: u64 = 4096;

    #[test]
    fn a_matched_map_and_unmap_is_consistent() {
        let mut m = MapIntervals::new();
        assert_eq!(m.map(0x1000, PAGE * 4, PAGE), MapAudit::Consistent);
        assert_eq!(m.unmap(0x1000, PAGE * 4), MapAudit::Consistent);
        assert_eq!(m.live_count(), 0);
    }

    /// The guest may establish another mapping without sending a map notice.
    /// Two releases alone cannot prove that its PTEs were cleared twice.
    #[test]
    fn a_second_unmap_of_one_range_is_named() {
        let mut m = MapIntervals::new();
        m.map(0x8000, PAGE, PAGE);
        assert_eq!(m.unmap(0x8000, PAGE), MapAudit::Consistent);
        let verdict = m.unmap(0x8000, PAGE);
        assert_eq!(verdict, MapAudit::UnmapOfUnmapped);
        assert!(!verdict.is_finding());
    }

    #[test]
    fn an_unmap_without_an_observed_map_is_counted_but_not_a_finding() {
        let mut m = MapIntervals::new();
        let verdict = m.unmap(0xdead_0000, PAGE);
        assert_eq!(verdict, MapAudit::UnmapOfUnmapped);
        assert!(!verdict.is_finding());
    }

    /// A release longer than its map clears PTEs past what was ever set.
    #[test]
    fn an_unmap_at_a_different_length_is_named() {
        let mut m = MapIntervals::new();
        m.map(0x2000, PAGE, PAGE);
        assert_eq!(
            m.unmap(0x2000, PAGE * 2),
            MapAudit::LengthMismatch { mapped_len: PAGE }
        );
    }

    #[test]
    fn a_map_over_a_live_range_is_named_whichever_end_overlaps() {
        // A later map starting inside an earlier one.
        let mut m = MapIntervals::new();
        m.map(0x10000, PAGE * 4, PAGE);
        assert_eq!(
            m.map(0x11000, PAGE, PAGE),
            MapAudit::OverlapsLive {
                gva: 0x10000,
                len: PAGE * 4
            }
        );

        // An earlier map reaching forward into a later one.
        let mut m = MapIntervals::new();
        m.map(0x20000, PAGE, PAGE);
        assert_eq!(
            m.map(0x1f000, PAGE * 4, PAGE),
            MapAudit::OverlapsLive {
                gva: 0x20000,
                len: PAGE
            }
        );
    }

    /// Adjacent ranges share no page, so tiling an address space is not an
    /// overlap — the common case must stay quiet or the instrument is noise.
    #[test]
    fn adjacent_ranges_do_not_overlap() {
        let mut m = MapIntervals::new();
        assert_eq!(m.map(0x1000, PAGE, PAGE), MapAudit::Consistent);
        assert_eq!(m.map(0x2000, PAGE, PAGE), MapAudit::Consistent);
        assert_eq!(m.map(0x3000, PAGE * 8, PAGE), MapAudit::Consistent);
        assert_eq!(m.live_count(), 3);
    }

    /// The guest's allocator ignores a sub-page length, so the map never
    /// happened in its tree even though the packet says it did.
    #[test]
    fn a_sub_page_length_is_named_and_still_tracked() {
        let mut m = MapIntervals::new();
        assert_eq!(m.map(0x5000, 8, PAGE), MapAudit::SubPage { len: 8 });
        // Tracked, so the release of the same range is recognised rather than
        // reported as an unmap of something unmapped.
        assert_eq!(m.unmap(0x5000, 8), MapAudit::Consistent);
    }

    /// A 16 KiB guest's page is the sub-page threshold, not the host's.
    #[test]
    fn the_sub_page_rule_follows_the_guest_page_size() {
        let mut m = MapIntervals::new();
        assert_eq!(m.map(0x4000, 4096, 16384), MapAudit::SubPage { len: 4096 });
        let mut m = MapIntervals::new();
        assert_eq!(m.map(0x4000, 16384, 16384), MapAudit::Consistent);
    }

    /// Deleting a task takes its address space with it.
    #[test]
    fn clearing_a_task_is_not_a_leak_and_does_not_poison_a_reused_id() {
        let mut m = MapIntervals::new();
        m.map(0x1000, PAGE, PAGE);
        m.clear();
        assert_eq!(m.live_count(), 0);
        assert_eq!(m.map(0x1000, PAGE, PAGE), MapAudit::Consistent);
    }

    /// The bound announces itself instead of quietly dropping entries, and it
    /// keeps announcing — so no later reading of this task can be mistaken for
    /// a clean one.
    #[test]
    fn exhausting_the_bound_is_reported_and_latches() {
        let mut m = MapIntervals::new();
        let mut saw_abandon = false;
        for i in 0..=(MapIntervals::MAX_LIVE as u64) {
            if m.map(0x1_0000_0000 + i * PAGE, PAGE, PAGE) == MapAudit::TrackingAbandoned {
                saw_abandon = true;
                break;
            }
        }
        assert!(saw_abandon, "the bound must announce itself");
        assert_eq!(m.map(0x10, PAGE, PAGE), MapAudit::TrackingAbandoned);
        assert_eq!(m.unmap(0x10, PAGE), MapAudit::TrackingAbandoned);
    }

    #[test]
    fn every_verdict_has_its_own_slug() {
        let all = [
            MapAudit::Consistent,
            MapAudit::OverlapsLive { gva: 0, len: 0 },
            MapAudit::UnmapOfUnmapped,
            MapAudit::LengthMismatch { mapped_len: 0 },
            MapAudit::SubPage { len: 0 },
            MapAudit::TrackingAbandoned,
        ];
        let mut slugs: Vec<&str> = all.iter().map(|a| a.slug()).collect();
        slugs.sort_unstable();
        let before = slugs.len();
        slugs.dedup();
        assert_eq!(slugs.len(), before, "two verdicts share a slug");
        assert!(!MapAudit::Consistent.is_finding());
        assert!(!MapAudit::UnmapOfUnmapped.is_finding());
        assert!(all[1..]
            .iter()
            .filter(|a| **a != MapAudit::UnmapOfUnmapped)
            .all(|a| a.is_finding()));
    }
}
