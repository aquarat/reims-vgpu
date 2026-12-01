//! Writes overlapping translations sampled at a guest task unmap notice.
//!
//! # Ownership limit
//!
//! The historical `released_*` names below describe a diagnostic hypothesis,
//! not a physical-page release proved by the packet. `CmdUnmapMemory` names a
//! task interval. Its PTE removal races consumption, and the guest may establish
//! new PTEs there without a map notice. A walk at consumption can therefore
//! sample a *new* mapping, not the translation being revoked. Nor does retiring
//! one task alias revoke another task's mapping or the independent IOSurface
//! mapper-ring lease. The arm64 mapper keeps its pages wired until its own
//! synchronous UNMAP completes; `mapw_unwit_no_walk` on that source is not a
//! missing task-PTE check. See [`crate::runtime::mapper::apply_capture`].
//!
//! A hit warrants investigating the writer's actual lifetime owner. It must not
//! be used to invalidate unrelated surface pages, or quoted as proof of a
//! write-after-free. The scenarios below explain what this instrument searches
//! for, subject to this limit.
//!
//! # Why [`crate::runtime::node_guard`] is not enough
//!
//! `node_guard` asks whether a host write landed on a page that **was already**
//! a page-table node. On a boot that panicked it read zero, and that result has
//! a blind spot which is now the leading reading of the whole defect:
//!
//! 1. Page `P` is an ordinary data page of task `T`, mapped for a surface.
//! 2. The guest sends `UnmapMemory`, and this device stamps it complete.
//! 3. The guest frees `P` and the allocator hands it back as a **page-table
//!    node** for some other tree.
//! 4. Work this device had in flight over step 1's mapping lands on `P`.
//!
//! `node_guard` first sees `P` as a node at step 3 or later, so the write at
//! step 4 is before its first sighting and reads as `FirstSight` rather than as
//! a finding.
//!
//! **The ordering claim this paragraph used to make is wrong and is worth not
//! repeating.** It said the guest submits the unmap, blocks on this device's
//! reply, and only then unwires — so that our stamp opened step 4. It does not
//! block: the submit and the unwire are adjacent, and measured, the guest
//! finishes unwiring before this device even reads the packet about nineteen
//! times in twenty. Nothing this device replies opens that window; the guest
//! opens it itself.
//!
//! This watches for a later write to the pages sampled at that notice. If the
//! sampled translation really was revoked and the writer had no independent
//! lease, the write would be a defect regardless of what the page became.
//! Those conditions require evidence outside this detector.
//!
//! # The guard is armed at the page, not swept from a watch
//!
//! This was a `BTreeMap` of released pages, judged against the write census
//! once per drain tranche. That shape cost the watched population per tranche,
//! which is why it carried a capacity — and the capacity is what decided what
//! it could see. Every macos-13 boot logged `watching=4071 refused=58595`: the
//! instrument held 6 % of its own subject and had never once reported.
//!
//! Inverted, the release marker lives in the [`crate::runtime::host_writes`]
//! cell for that page — the same cell every writer that names its pages already
//! touches. Arming, disarming and detection are each one cell access, no sweep
//! exists, and the armed population is bounded only by the guest's own
//! releases. This module is what the readings *mean*; `host_writes` is where
//! they are kept.
//!
//! # Terminals, not a horizon
//!
//! A page stops being armed when the guest hands it back — at which point
//! writing to it is legitimate, and keeping it would report ordinary work as a
//! defect — or when it reports. Neither is a duration chosen in advance.
//!
//! "Hands it back" has three forms, and a rail that has only the first reports
//! every recycled page on a guest that never uses it:
//!
//! 1. **A map notice** for a range that translates to the page, from any task.
//!    A guest page is guest-physical and more than one task can map it — a
//!    shared IOSurface is exactly that — so the guard is keyed by page and any
//!    task mapping it disarms it.
//! 2. **A surface record the guest rewrote** to name the page. The arm64 mapper
//!    reads a surface's page list out of the guest's own structure, and
//!    adopting a list that *changed* presents its pages
//!    ([`crate::runtime::host_writes::HostWrites::present_pages`]). An
//!    unchanged list presents nothing: it shows no act of the guest's since the
//!    release.
//! 3. **A live translation the release did not revoke.** A writer that walks a
//!    task's table for the write it is making, and reaches the page from a
//!    different task or a different address than the one unmapped, has read a
//!    translation the guest holds now. The page leaves the guard, counted as
//!    `released_page_rewired`.
//!
//! The second and third are not conveniences. A macos-26 arm64 guest sends
//! **no map notice at all** — `map_audit_consistent` reads zero over a whole
//! driven UI run while `map_audit_unmap_of_unmapped` counts every unmap — so
//! with the first form alone nothing ever left the guard. Four driven runs
//! reported 143 to 461 findings each, and every one was a page released from a
//! task's range tens of thousands of recorded writes earlier, since wired
//! somewhere else: every task-span finding walked an address outside the
//! unmapped range, and every surface finding went through a page list first
//! adopted more than a second after the release.
//!
//! # What still reports
//!
//! The sample records the task and address the page stood at, and that is what
//! a later write is compared against:
//!
//! - a walk through **that task and that address** that still lands on the
//!   page may be using the revoked translation or a newly established one;
//! - a write through a **cached page list** read before the release shows
//!   nothing about the guest's task tables now. Its own lease may still be live;
//! - a write that names its pages some other way, or a release that named no
//!   translation, is judged by the page alone, as before.
//!
//! The residue, stated: a guest that unmaps an address and later wires the
//! *same* page at the *same* address of the same task, with no notice, is
//! indistinguishable from one that never unwired it, and reports. And the
//! guard still cannot see a write whose pages were named before the release
//! and whose bytes land after it — the record is made when the pages are
//! named.
//!
//! # What a finding means, and what it does not
//!
//! `released_write_after_release` means: after the detector recorded a page at
//! an unmap notice, a writer named that page without a disarming observation.
//! It does not establish whether the sampled translation was already a new
//! mapping or the writer held an independent lease. A write that names no pages
//! cannot implicate a page or clear one;
//! those are counted separately rather than guessed at in either direction.
//!
//! It does **not** mean the write reached a page table or that the writer's
//! lifetime contract was violated.

/// Report writes overlapping the detector's still-armed unmap samples.
///
/// Runs on the drain tranche. Unlike the sweep this replaced, the work here is
/// draining a queue that is empty on every tranche of every healthy boot; the
/// detection itself happened at the write.
pub fn sweep(state: &mut crate::model::DeviceState) {
    let writes = &mut state.host_writes;
    crate::runtime::drain::note_store_route_n("released_page_rewired", writes.take_rewired_pages());
    for hit in writes.take_released_writes() {
        crate::runtime::drain::note_store_route("released_write_after_release");
        if !crate::observe::first_sight("released_write_after_release", hit.gpa) {
            continue;
        }
        crate::observe::fail(format!(
            "released_pages reason=released_write_after_release gpa={:#x} \
             released_at={} wrote_at={} armed={} {} released_from={} (a host write overlaps a \
             translation sampled at an unmap notice; check subsequent remapping and the \
             writer's independent lifetime before attributing a write-after-free)",
            hit.gpa,
            hit.released_at,
            hit.wrote_at,
            writes.armed_pages(),
            hit.origin,
            match hit.revoked {
                Some(revoked) => format!("task:{}/gva:{:#x}", revoked.task, revoked.gva),
                None => "unnamed".to_owned(),
            },
        ));
    }
}

/// The guard's own levels, at most once per census interval.
///
/// `armed` is the population the guard is watching, and unlike the watch this
/// replaced it is the guest's number rather than a capacity. `dropped` non-zero
/// means findings arrived faster than the drain and the reported set is smaller
/// than the real one; `unnamed` counts the writes that could neither implicate
/// an armed page nor clear it.
///
/// **The cadence is enforced here and cannot be left to the call site.** This is
/// called from the drain tranche, beside [`sweep`], which genuinely wants to run
/// every tranche — so a levels line with no gate of its own inherits the tranche
/// rate. It did: a driven macos-13 window ran 363 tranches a second and this
/// emitted 8 297 lines over 25 s, **62 % of every line in the log**, while its
/// own doc said "on the census cadence".
///
/// The gate is [`crate::runtime::surface_cache::note_cache_levels`]'s, deliberately:
/// sharing the one-second interval is what lets a boot read this row-for-row
/// against `store_routes` and `drain_duty`.
pub fn note_levels(state: &crate::model::DeviceState) {
    static LAST_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    let writes = &state.host_writes;
    if writes.armed_pages() == 0
        && writes.dropped_released_writes() == 0
        && writes.unnamed_writes_while_armed() == 0
    {
        return;
    }
    if !claim_census_interval(&LAST_MS, crate::observe::elapsed_ms() as u64) {
        return;
    }
    crate::observe::off(format!(
        "released_pages_levels armed={} dropped={} unnamed={}",
        writes.armed_pages(),
        writes.dropped_released_writes(),
        writes.unnamed_writes_while_armed(),
    ));
}

/// The census interval every levels line in this device shares.
///
/// One second, so `released_pages_levels`, `cache_levels`, `store_routes` and
/// `drain_duty` all describe the same window and can be read as one row.
const CENSUS_INTERVAL_MS: u64 = 1_000;

/// Atomically claim the next census interval, or refuse.
///
/// Split out and given the clock as an argument for the same reason
/// `drain::claim_display_vbl` is: a rate gate written inline against
/// `elapsed_ms()` can only be checked by a boot, and this one was wrong for as
/// long as it was inline. Here it is a pure function of `(last, now)` and the
/// tests below pin both edges.
///
/// The claimed timestamp is set to `now` rather than advanced by one interval —
/// the opposite of the VBL grid, and deliberately. A VBL is a cadence the guest
/// latches onto, so its phase must not drift; this is a sample of a level, where
/// landing exactly on a grid buys nothing and back-dating would let a burst of
/// tranches after a long stall each emit a line.
fn claim_census_interval(last_ms: &std::sync::atomic::AtomicU64, now_ms: u64) -> bool {
    use std::sync::atomic::Ordering;
    let last = last_ms.load(Ordering::Relaxed);
    if now_ms.saturating_sub(last) < CENSUS_INTERVAL_MS {
        return false;
    }
    // Losing the race only costs a skipped interval, never a double line.
    last_ms
        .compare_exchange(last, now_ms, Ordering::Relaxed, Ordering::Relaxed)
        .is_ok()
}

#[cfg(test)]
mod tests {
    use crate::runtime::host_writes::HostWrites;

    use super::*;

    const P: u64 = 4096;

    /// A finding names the writer and the object it wrote, so a boot's findings
    /// can be sorted by which rail wrote after the release — the question a
    /// count of pages alone could not answer.
    #[test]
    fn a_finding_names_the_writer_that_wrote_after_the_release() {
        use crate::runtime::host_writes::HostWriteOrigin;
        let mut w = HostWrites::default();
        w.release_page(9 * P);
        w.release_page(11 * P);
        let span = HostWriteOrigin::TaskSpan {
            site: "gva_view_walk",
            task: 12,
            gva: 0x2c8000,
        };
        w.note_pages(span, vec![9 * P]);
        let surface = HostWriteOrigin::Mapping {
            site: "mapping_write",
            mapping: 37,
        };
        w.note_page_iter(surface, [11 * P]);
        let found = w.take_released_writes();
        assert_eq!(found.len(), 2);
        assert_eq!(found[0].origin, span);
        assert_eq!(found[1].origin, surface);
        assert_eq!(
            found[0].origin.to_string(),
            "writer=gva_view_walk task=12 gva=0x2c8000"
        );
        assert_eq!(found[1].origin.to_string(), "writer=mapping_write mid=37");
        assert_eq!(
            HostWriteOrigin::GuestPlane {
                site: "gva_plane_gpu_licence",
                gva: 0x1000,
                texture_ref: 4
            }
            .to_string(),
            "writer=gva_plane_gpu_licence gva=0x1000 ref=4"
        );
    }

    /// **A page the guest wired somewhere else is not a finding.** The release
    /// revoked one address of one task; a walk that reaches the page from a
    /// different task is reading a translation the guest has not taken back.
    /// This is every reading a macos-26 UI run produced: that guest sends no
    /// map notice at all, so a recycled page had no other way to leave.
    #[test]
    fn a_write_through_another_tasks_live_translation_is_not_a_finding() {
        use crate::runtime::host_writes::HostWriteOrigin;
        let mut w = HostWrites::default();
        w.release_translation(4, 0x40 * P, 9 * P);
        w.note_pages(
            HostWriteOrigin::TaskSpan {
                site: "gva_view_walk",
                task: 12,
                gva: 0x40 * P,
            },
            vec![9 * P],
        );
        assert!(w.take_released_writes().is_empty());
        assert_eq!(w.armed_pages(), 0, "a rewired page leaves the guard");
        assert_eq!(w.take_rewired_pages(), 1, "and is counted, not dropped");
        assert_eq!(w.take_rewired_pages(), 0, "once");
    }

    /// The same task reaching the page from an address the release did not
    /// cover is the guest's own rewiring too.
    #[test]
    fn a_write_through_another_address_of_the_same_task_is_not_a_finding() {
        use crate::runtime::host_writes::HostWriteOrigin;
        let mut w = HostWrites::default();
        w.release_translation(4, 0x40 * P, 9 * P);
        w.note_pages(
            HostWriteOrigin::TaskSpan {
                site: "gva_view_walk",
                task: 4,
                gva: 0x80 * P + 12,
            },
            vec![8 * P, 9 * P],
        );
        assert!(w.take_released_writes().is_empty());
        assert_eq!(w.take_rewired_pages(), 1);
    }

    /// **The write the guard exists for still reports.** A walk through the
    /// very address the guest unmapped, landing on the very page it stood at,
    /// is this device using a translation it was told to stop using — and the
    /// finding says which.
    #[test]
    fn a_write_through_the_revoked_translation_is_the_finding() {
        use crate::runtime::host_writes::{HostWriteOrigin, Revoked};
        let mut w = HostWrites::default();
        w.release_translation(4, 0x40 * P + 7, 9 * P);
        // The span starts two pages below the revoked address and inside its
        // first page; the armed page is its third.
        w.note_pages(
            HostWriteOrigin::TaskSpan {
                site: "gva_view_walk",
                task: 4,
                gva: 0x3e * P + 100,
            },
            vec![2 * P, 5 * P, 9 * P],
        );
        let found = w.take_released_writes();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].gpa, 9 * P);
        assert_eq!(
            found[0].revoked,
            Some(Revoked {
                task: 4,
                gva: 0x40 * P
            }),
            "the address is recorded at its page"
        );
        assert_eq!(w.take_rewired_pages(), 0);
    }

    /// A span that stops one page short of the revoked address did not go
    /// through it; one that reaches it did. The edge is the page count.
    #[test]
    fn the_span_test_is_exact_at_both_edges() {
        use crate::runtime::host_writes::HostWriteOrigin;
        let span = |gva| HostWriteOrigin::TaskSpan {
            site: "gva_view_walk",
            task: 4,
            gva,
        };
        // Ends at page 0x3f: outside.
        let mut w = HostWrites::default();
        w.release_translation(4, 0x40 * P, 9 * P);
        w.note_pages(span(0x3e * P), vec![9 * P, 3 * P]);
        assert!(w.take_released_writes().is_empty());
        // Ends at page 0x40: through it.
        let mut w = HostWrites::default();
        w.release_translation(4, 0x40 * P, 9 * P);
        w.note_pages(span(0x3f * P), vec![3 * P, 9 * P]);
        assert_eq!(w.take_released_writes().len(), 1);
        // Starts one page above: outside.
        let mut w = HostWrites::default();
        w.release_translation(4, 0x40 * P, 9 * P);
        w.note_pages(span(0x41 * P), vec![9 * P]);
        assert!(w.take_released_writes().is_empty());
    }

    /// **A cached page list is not a live walk.** A surface mapping's writer
    /// names pages from a list read earlier, so reaching a released page
    /// through it shows nothing about what the guest's tables say now. This is
    /// the write-after-free the guard was built for and it must keep reporting
    /// whichever task the release came from.
    #[test]
    fn a_write_through_a_cached_page_list_is_still_a_finding() {
        use crate::runtime::host_writes::HostWriteOrigin;
        let mut w = HostWrites::default();
        w.release_translation(4, 0x40 * P, 9 * P);
        w.note_page_iter(
            HostWriteOrigin::Mapping {
                site: "mapping_write_contig",
                mapping: 37,
            },
            [8 * P, 9 * P],
        );
        let found = w.take_released_writes();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].gpa, 9 * P);
        assert_eq!(w.take_rewired_pages(), 0);
    }

    /// A release that named no translation cannot be told from the write, so
    /// nothing exonerates it.
    #[test]
    fn a_release_without_a_translation_is_never_exonerated() {
        use crate::runtime::host_writes::HostWriteOrigin;
        let mut w = HostWrites::default();
        w.release_page(9 * P);
        w.note_pages(
            HostWriteOrigin::TaskSpan {
                site: "gva_view_walk",
                task: 12,
                gva: 0x1000 * P,
            },
            vec![9 * P],
        );
        assert_eq!(w.take_released_writes().len(), 1);
    }

    /// A page list the guest rewrote presents its pages: they leave the guard,
    /// and a page released *after* that is armed afresh.
    #[test]
    fn a_presented_page_leaves_the_guard_and_a_later_release_arms_it_again() {
        use crate::runtime::host_writes::HostWriteOrigin;
        let surface = HostWriteOrigin::Mapping {
            site: "mapping_write_contig",
            mapping: 37,
        };
        let mut w = HostWrites::default();
        w.release_translation(4, 0x40 * P, 9 * P);
        w.release_translation(4, 0x41 * P, 10 * P);
        assert_eq!(w.present_pages([9 * P, 20 * P]), 1, "one of them was armed");
        assert_eq!(w.armed_pages(), 1);
        w.note_page_iter(surface, [9 * P]);
        assert!(w.take_released_writes().is_empty());

        w.release_translation(4, 0x40 * P, 9 * P);
        w.note_page_iter(surface, [9 * P]);
        assert_eq!(
            w.take_released_writes().len(),
            1,
            "the list was read before this release and says nothing about it"
        );
    }

    /// The translation record holds armed pages only.
    #[test]
    fn a_remapped_page_forgets_the_translation_it_was_released_from() {
        use crate::runtime::host_writes::HostWriteOrigin;
        let mut w = HostWrites::default();
        w.release_translation(4, 0x40 * P, 9 * P);
        assert!(w.remap_page(9 * P));
        assert!(!w.remap_page(9 * P), "it was armed once");
        // Released again with no translation: the old one must not answer.
        w.release_page(9 * P);
        w.note_pages(
            HostWriteOrigin::TaskSpan {
                site: "gva_view_walk",
                task: 12,
                gva: 0,
            },
            vec![9 * P],
        );
        let found = w.take_released_writes();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].revoked, None);
    }

    /// A released page nobody writes to reports nothing and stays armed — it is
    /// waiting for a write that may still come.
    #[test]
    fn a_released_page_nobody_wrote_to_stays_armed_and_quiet() {
        let mut w = HostWrites::default();
        w.release_page(9 * P);
        w.note_pages(
            crate::runtime::host_writes::HostWriteOrigin::Unattributed,
            vec![3 * P, 4 * P],
        );
        assert!(w.take_released_writes().is_empty());
        assert_eq!(w.armed_pages(), 1);
    }

    /// A write after the release is the finding, it carries both epochs, and it
    /// is reported exactly once.
    #[test]
    fn a_write_after_the_release_is_reported_once() {
        let mut w = HostWrites::default();
        w.note_pages(
            crate::runtime::host_writes::HostWriteOrigin::Unattributed,
            vec![P],
        );
        let released_at = w.epoch();
        w.release_page(9 * P);
        w.note_pages(
            crate::runtime::host_writes::HostWriteOrigin::Unattributed,
            vec![9 * P],
        );

        let found = w.take_released_writes();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].gpa, 9 * P);
        assert_eq!(found[0].released_at, released_at);
        assert_eq!(found[0].wrote_at, w.epoch());
        assert_eq!(
            w.armed_pages(),
            0,
            "a page that reported is not armed again"
        );

        w.note_pages(
            crate::runtime::host_writes::HostWriteOrigin::Unattributed,
            vec![9 * P],
        );
        assert!(
            w.take_released_writes().is_empty(),
            "one late write is one finding, not one per write for the rest of the boot"
        );
    }

    /// A write *before* the release says nothing — that is ordinary work on a
    /// page the guest still wanted us in.
    #[test]
    fn a_write_before_the_release_is_not_a_finding() {
        let mut w = HostWrites::default();
        w.note_pages(
            crate::runtime::host_writes::HostWriteOrigin::Unattributed,
            vec![9 * P],
        );
        w.release_page(9 * P);
        assert!(w.take_released_writes().is_empty());
        assert_eq!(w.armed_pages(), 1, "still armed, still waiting");
    }

    /// A page the guest maps again leaves the guard, so the writes that follow
    /// are ordinary work and not findings. Without this every recycled page
    /// would report.
    #[test]
    fn a_remapped_page_leaves_the_guard() {
        let mut w = HostWrites::default();
        w.release_page(9 * P);
        w.remap_page(9 * P);
        assert_eq!(w.armed_pages(), 0);
        w.note_pages(
            crate::runtime::host_writes::HostWriteOrigin::Unattributed,
            vec![9 * P],
        );
        assert!(w.take_released_writes().is_empty());
    }

    /// A page released by one task and mapped by **another** is disarmed.
    ///
    /// This is the whole reason the guard is not keyed by task. A shared surface
    /// is mapped by more than one task, so keying by task would arm the page on
    /// the first unmap and then report every legitimate write arriving through
    /// the other task's live mapping — a finding per shared page per boot, all
    /// of them wrong, in an instrument whose only value is that a hit is a
    /// proof. The guard is page-keyed, so there is no task to key by.
    #[test]
    fn a_page_mapped_again_by_a_different_task_is_disarmed() {
        let mut w = HostWrites::default();
        w.release_page(9 * P);
        w.remap_page(9 * P);
        w.note_pages(
            crate::runtime::host_writes::HostWriteOrigin::Unattributed,
            vec![9 * P],
        );
        assert!(
            w.take_released_writes().is_empty(),
            "a write through the other task's live mapping is ordinary work"
        );
    }

    /// Releasing a page twice keeps the first epoch, so a write that already
    /// happened is not forgiven by the second release.
    #[test]
    fn a_second_release_does_not_forgive_a_write_that_already_landed() {
        let mut w = HostWrites::default();
        w.note_pages(
            crate::runtime::host_writes::HostWriteOrigin::Unattributed,
            vec![P],
        );
        let first = w.epoch();
        w.release_page(9 * P);
        w.note_pages(
            crate::runtime::host_writes::HostWriteOrigin::Unattributed,
            vec![7 * P],
        );
        w.release_page(9 * P);
        w.note_pages(
            crate::runtime::host_writes::HostWriteOrigin::Unattributed,
            vec![9 * P],
        );
        let found = w.take_released_writes();
        assert_eq!(found.len(), 1);
        assert_eq!(
            found[0].released_at, first,
            "the finding is measured from the first release, not the second"
        );
    }

    /// A write that named no pages cannot judge an armed one, in either
    /// direction, and says so rather than reading as a clean sheet.
    #[test]
    fn an_unnamed_write_is_counted_and_is_not_a_finding() {
        let mut w = HostWrites::default();
        w.note_unknown();
        assert_eq!(
            w.unnamed_writes_while_armed(),
            0,
            "nothing armed, nothing to be undecided about"
        );
        w.release_page(9 * P);
        w.note_unknown();
        assert!(w.take_released_writes().is_empty());
        assert_eq!(w.unnamed_writes_while_armed(), 1);
        assert_eq!(
            w.armed_pages(),
            1,
            "an unnamed write neither clears nor arms"
        );
    }

    /// **The population is the guest's, not a capacity.** The watch this
    /// replaced held 4096 pages and every macos-13 boot refused 58 595 of the
    /// 62 666 the guest released — 93 % of the instrument's own subject, unseen.
    /// A release of that size is now armed in full and each page still answers.
    #[test]
    fn sixty_thousand_released_pages_are_all_armed_and_all_answer() {
        const N: u64 = 62_666;
        let mut w = HostWrites::default();
        w.note_pages(
            crate::runtime::host_writes::HostWriteOrigin::Unattributed,
            vec![0],
        );
        for page in 1..=N {
            w.release_page(page * P);
        }
        assert_eq!(w.armed_pages(), N);
        // The last page released is well past any capacity the watch had.
        w.note_pages(
            crate::runtime::host_writes::HostWriteOrigin::Unattributed,
            vec![N * P],
        );
        let found = w.take_released_writes();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].gpa, N * P);
        assert_eq!(w.armed_pages(), N - 1);
    }

    /// A page armed before this device has ever written is still armed. Epoch 0
    /// means "never written", so an arm that stored it would be indistinguishable
    /// from an unarmed cell and the guard would be blind for the whole first
    /// write of a boot.
    #[test]
    fn a_page_released_before_the_first_write_is_still_armed() {
        let mut w = HostWrites::default();
        assert_eq!(w.epoch(), 0, "nothing written yet");
        w.release_page(9 * P);
        assert_eq!(w.armed_pages(), 1);
        w.note_pages(
            crate::runtime::host_writes::HostWriteOrigin::Unattributed,
            vec![9 * P],
        );
        assert_eq!(w.take_released_writes().len(), 1);
    }

    /// A whole-chunk write is the one path that does not touch cells one by one,
    /// and it must still find an armed page inside the chunk it covers.
    #[test]
    fn a_whole_chunk_write_finds_an_armed_page_inside_it() {
        let pages: std::sync::Arc<[u64]> =
            (0..512u64).map(|page| page * P).collect::<Vec<_>>().into();
        let footprint = crate::runtime::guest_ram::GuestPageFootprint::new(pages, P)
            .expect("one contiguous allocation");
        let mut w = HostWrites::default();
        w.release_page(300 * P);
        w.note_footprint(
            crate::runtime::host_writes::HostWriteOrigin::Unattributed,
            &footprint,
        );
        let found = w.take_released_writes();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].gpa, 300 * P);
    }

    /// The report queue bounds the alarms, not the guard. What it cannot hold is
    /// counted, and every page it did not report is still disarmed exactly once.
    #[test]
    fn a_flood_of_findings_is_counted_rather_than_lost_silently() {
        let mut w = HostWrites::default();
        w.note_pages(
            crate::runtime::host_writes::HostWriteOrigin::Unattributed,
            vec![0],
        );
        let pages: Vec<u64> = (1..=200u64).map(|page| page * P).collect();
        for &gpa in &pages {
            w.release_page(gpa);
        }
        w.note_pages(
            crate::runtime::host_writes::HostWriteOrigin::Unattributed,
            pages,
        );
        let found = w.take_released_writes();
        assert_eq!(found.len() as u64 + w.dropped_released_writes(), 200);
        assert!(
            w.dropped_released_writes() > 0,
            "200 findings, a queue of 64"
        );
        assert_eq!(
            w.armed_pages(),
            0,
            "a dropped report still disarms its page"
        );
    }

    /// Arm64's wider pages occupy one cell, so a release and a write of the same
    /// guest page cannot land in different cells.
    #[test]
    fn arm64_pages_arm_and_report_at_arm64_geometry() {
        const ARM_PAGE: u64 = 1 << crate::model::PAGE_SHIFT_ARM64E;
        let mut w = HostWrites::new(crate::model::PAGE_SHIFT_ARM64E);
        w.release_page(3 * ARM_PAGE);
        // An address inside the same 16 KiB page, not at its base.
        w.note_pages(
            crate::runtime::host_writes::HostWriteOrigin::Unattributed,
            vec![3 * ARM_PAGE + 4096],
        );
        let found = w.take_released_writes();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].gpa, 3 * ARM_PAGE);
    }

    /// The gate that makes this a census line and not a per-tranche one.
    ///
    /// A driven macos-13 window runs ~363 drain tranches a second and
    /// `note_levels` is called from every one of them, so without a claim here
    /// the level is emitted 363 times a second. This asserts the tranche rate
    /// cannot get through: 363 calls spread across one second yield one line.
    #[test]
    fn a_seconds_worth_of_tranches_claims_one_census_interval() {
        let last = std::sync::atomic::AtomicU64::new(0);
        // Start at a nonzero clock so the first call is not a special case of
        // the zero initialiser.
        let base = 5_000;
        assert!(claim_census_interval(&last, base), "the first sample emits");

        // Up to 362, not 363: the 363rd tranche lands exactly on `base + 1000`,
        // which is a full interval later and is *supposed* to claim. It is the
        // next assertion, not part of this one.
        let claims = (1..363)
            .filter(|i| claim_census_interval(&last, base + (1000 * i) / 363))
            .count();
        assert_eq!(claims, 0, "a tranche inside the interval must not emit");

        assert!(
            claim_census_interval(&last, base + CENSUS_INTERVAL_MS),
            "the tranche that reaches the next interval emits"
        );
    }

    /// A stall does not bank intervals it slept through.
    ///
    /// The claim moves to `now`, not forward by one interval, so the tranches
    /// that arrive in a burst after a long drain stall produce one line between
    /// them rather than one per interval the stall covered.
    #[test]
    fn a_long_stall_does_not_release_a_burst_of_lines() {
        let last = std::sync::atomic::AtomicU64::new(0);
        assert!(claim_census_interval(&last, 1_000));
        // Ten intervals pass inside one tranche, then the burst arrives.
        assert!(claim_census_interval(&last, 11_000));
        let banked = (1..=10)
            .filter(|i| claim_census_interval(&last, 11_000 + i))
            .count();
        assert_eq!(banked, 0, "the stall must not bank a line per interval");
    }
}
