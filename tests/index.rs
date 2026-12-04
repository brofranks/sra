//! Public contracts for native indexes over bound function managers.
//!
//! The `tiny` fixture binds one two-bit manager on each built-in backend,
//! so every tuple can be checked against a closure over `0..4`. Most indexes
//! start with one slot beside the two constants to exercise maintenance.
//! The reentrant backends expose partition ownership and memo behavior
//! through the public index and scalar interfaces.

use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::{Arc, Barrier};
use std::thread;

use sra::backend::{Backend, BoolOp, Function};
use sra::bdd::BddStore;
use sra::context::{Context, ManagerId};
use sra::index::{Index, IndexRoot};
use sra::scalar::ScalarSort;
use sra::sparse::SparseStore;
use sra::util::count::Count;
use std::mem::DropGuard;

#[path = "support/reentrant.rs"]
mod reentrant;

use reentrant::Reentrant;

const BV2: ScalarSort = ScalarSort::bv(2);

fn tiny() -> (Context, [ManagerId; 2]) {
    let mut cx = Context::empty();
    cx.register_backend("bdd", BddStore::with_capacity(8, 16, 1));
    cx.register_backend("sparse", SparseStore::with_capacity(8, 16, 1));
    let ids = ["bdd", "sparse"].map(|name| cx.bind(name, BV2));
    (cx, ids)
}

fn reentrant_backends() -> [Reentrant; 2] {
    let (other, [_, a]) = tiny();
    let nested = Index::with_capacity(&other, &[a], 8, 16);
    let stores: [Arc<dyn Backend>; 2] = [
        Arc::new(BddStore::with_capacity(8, 16, 1)),
        Arc::new(SparseStore::with_capacity(8, 16, 1)),
    ];
    let other = Arc::new(other);
    stores.map(|store| Reentrant::new(Arc::clone(&other), nested, store.bind(BV2).unwrap()))
}

fn reentrant_indexes(arity: usize, nodes: usize, edges: usize) -> [(Context, Index, Reentrant); 2] {
    reentrant_backends().map(|backend| {
        let mut cx = Context::empty();
        cx.register_backend("reentrant", backend.clone());
        let a = cx.bind("reentrant", BV2);
        let index = Index::with_capacity(&cx, &vec![a; arity], nodes, edges);
        (cx, index, backend)
    })
}

fn scalar<'a>(
    mgr: &'a dyn sra::backend::FunctionManager,
    words: &[u64],
) -> impl std::ops::Deref<Target = Function> + 'a {
    DropGuard::new(mgr.set(words), |f| mgr.dec_ref(f))
}

fn point(cx: &Context, index: Index, value: u64) -> IndexRoot {
    index.values(cx, 0, &[value], &[index.full(cx)])
}

fn rejects(expected: &str, run: impl FnOnce()) {
    let panic = catch_unwind(AssertUnwindSafe(run)).expect_err("operation was accepted");
    let message = panic
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| panic.downcast_ref::<String>().map(String::as_str))
        .unwrap();
    assert!(message.contains(expected), "unexpected panic: {message}");
}

fn assert_members(cx: &Context, root: &IndexRoot, holds: impl Fn(u64, u64) -> bool) {
    let mut n = 0;
    for x in 0..4 {
        for y in 0..4 {
            let expected = holds(x, y);
            assert_eq!(root.contains(cx, &[x, y]), expected, "at ({x}, {y})");
            n += u64::from(expected);
        }
    }
    assert_eq!(root.count(cx), n);
    assert_eq!(root.is_empty(cx), n == 0);
}

// --- layouts ----

#[test]
fn indexes_share_storage_by_exact_ordered_layout() {
    let (cx, [a, b]) = tiny();
    let (other_cx, foreign) = tiny();
    let index = Index::with_capacity(&cx, &[a, b], 3, 2);
    let other = Index::with_capacity(&cx, &[b, a], 3, 2);
    assert_eq!(index, Index::new(&cx, &[a, b]));
    assert_ne!(index, other);
    let message = "index roots must share a physical layout";
    let foreign_index = Index::with_capacity(&other_cx, &foreign, 3, 2);
    rejects("index belongs to another context", || {
        let _ = foreign_index.empty(&cx);
    });
    assert_eq!(index.arity(&cx), 2);
    assert_eq!([index.manager(&cx, 0), index.manager(&cx, 1)], [a, b]);
    let foreign_root = foreign_index.full(&other_cx);
    rejects(message, || {
        drop(index.full(&cx).apply(&cx, BoolOp::And, &foreign_root));
    });
    rejects(message, || {
        drop(index.full(&cx).apply(&cx, BoolOp::And, &other.full(&cx)));
    });
    rejects(message, || {
        drop(index.values(&cx, 0, &[1], &[other.full(&cx)]))
    });
    rejects(message, || {
        drop(index.cases(&cx, 0, &other.empty(&cx), &[]))
    });
    rejects(message, || {
        drop(index.cases(
            &cx,
            0,
            &index.empty(&cx),
            &[((a, Function::TRUE), &other.full(&cx))],
        ));
    });
    // The second ID has the level's slot in another context.
    for wrong in [b, foreign[0]] {
        rejects("case must use the level's manager", || {
            drop(index.cases(
                &cx,
                0,
                &index.empty(&cx),
                &[((wrong, Function::TRUE), &index.full(&cx))],
            ));
        });
    }
    rejects("manager belongs to another context", || {
        let _ = Index::new(&cx, &foreign);
    });
}

#[test]
fn constant_roots_require_their_own_context() {
    let (cx, [a, _]) = tiny();
    let other = Context::empty();
    let index = Index::with_capacity(&cx, &[a], 2, 0);
    let message = "index belongs to another context";
    rejects(message, || {
        let _ = index.full(&other);
    });
    for root in [index.empty(&cx), index.full(&cx)] {
        rejects(message, || {
            root.is_empty(&other);
        });
        rejects(message, || {
            root.count(&other);
        });
        rejects(message, || {
            let _ = root.retain(&other);
        });
        rejects(message, || root.release(&other));
    }
}

#[test]
fn rejected_capacity_leaves_the_index_registry_usable() {
    let cx = Context::empty();
    rejects("index node capacity must fit", || {
        let _ = Index::with_capacity(&cx, &[], 1, 0);
    });
    #[cfg(target_pointer_width = "32")]
    rejects("unique-table capacity overflow", || {
        let _ = Index::with_capacity(&cx, &[], u32::MAX as usize, 0);
    });
    assert_eq!(Index::with_capacity(&cx, &[], 2, 0).full(&cx).count(&cx), 1);
    rejects("index node capacity must fit", || {
        let _ = Index::with_capacity(&cx, &[], 1, 0);
    });
    #[cfg(target_pointer_width = "64")]
    {
        let overflow = u32::MAX as usize + 1;
        rejects("index node capacity must fit", || {
            let _ = Index::with_capacity(&cx, &[], overflow, 0);
        });
        rejects("index edge capacity overflow", || {
            let _ = Index::with_capacity(&cx, &[], 2, overflow);
        });
    }
}

#[test]
fn concurrent_first_requests_share_an_index() {
    let cx = Context::empty();
    let barrier = Barrier::new(2);
    let open = || {
        barrier.wait();
        Index::with_capacity(&cx, &[], 2, 0)
    };
    thread::scope(|s| {
        let a = s.spawn(open);
        let b = open();
        assert_eq!(a.join().unwrap_or_else(|p| resume_unwind(p)), b);
    });
}

// --- construction ----

#[test]
fn cases_check_explicit_default_overlaps_in_both_orders() {
    let (cx, mgrs) = tiny();
    for a in mgrs {
        let index = Index::with_capacity(&cx, &[a], 3, 2);
        let (empty, full) = (index.empty(&cx), index.full(&cx));
        let mgr = cx.resolve(a);
        let (p, q) = (scalar(mgr, &[1, 2]), scalar(mgr, &[2, 3]));
        let (p, q) = ((a, *p), (a, *q));
        let (a, b) = ((p, &full), (q, &empty));
        for cases in [[a, b], [b, a]] {
            rejects("cases with different labels overlap", || {
                drop(index.cases(&cx, 0, &empty, &cases));
            });
        }
        let agrees = index.cases(&cx, 0, &empty, &[(p, &full), (q, &full)]);
        assert_eq!(agrees.count(&cx), 3);
        assert!(!agrees.contains(&cx, &[0]));
        assert!(agrees.contains(&cx, &[2]));
        agrees.release(&cx);
    }
}

#[test]
fn only_retained_children_must_follow_their_parent() {
    let (cx, mgrs) = tiny();
    for a in mgrs {
        let index = Index::with_capacity(&cx, &[a, a], 3, 2);
        let (empty, full) = (index.empty(&cx), index.full(&cx));
        let earlier = index.values(&cx, 0, &[1], std::slice::from_ref(&full));
        let held = scalar(cx.resolve(a), &[1]);
        let p = (a, *held);
        let collapsed = index.cases(&cx, 1, &earlier, &[(p, &earlier)]);
        assert_members(&cx, &collapsed, |x, _| x == 1);
        let covered = index.cases(&cx, 1, &earlier, &[((a, Function::TRUE), &full)]);
        assert_members(&cx, &covered, |_, _| true);
        let message = "index child must follow its parent level";
        rejects(message, || {
            drop(index.cases(&cx, 0, &empty, &[(p, &earlier)]));
        });
        rejects(message, || {
            drop(index.cases(&cx, 1, &empty, &[(p, &earlier)]));
        });
        rejects(message, || {
            drop(index.values(&cx, 1, &[1], std::slice::from_ref(&earlier)));
        });
        for root in [earlier, collapsed, covered] {
            root.release(&cx);
        }
    }
}

#[test]
fn values_require_sorted_packed_keys_and_nonempty_children() {
    let (cx, mgrs) = tiny();
    for a in mgrs {
        let index = Index::with_capacity(&cx, &[a], 3, 2);
        let full = index.full(&cx);
        let children = [full.retain(&cx), full.retain(&cx)];
        for keys in [[2, 1], [1, 1]] {
            rejects("values are not sorted and distinct", || {
                drop(index.values(&cx, 0, &keys, &children));
            });
        }
        rejects("one case label per key", || {
            drop(index.values(&cx, 0, &[1], &children));
        });
        rejects("values require nonempty continuations", || {
            drop(index.values(&cx, 0, &[1], &[index.empty(&cx)]));
        });
        assert!(index.values(&cx, 0, &[], &[]).is_empty(&cx));
        assert_eq!(
            index
                .values(
                    &cx,
                    0,
                    &[0, 1, 2, 3],
                    &[full.retain(&cx), full.retain(&cx), full.retain(&cx), full]
                )
                .count(&cx),
            4,
        );
    }
}

#[test]
fn construction_can_build_an_independent_index() {
    for (cx, index, _) in reentrant_indexes(1, 8, 16) {
        let root = index.values(&cx, 0, &[0, 3], &[index.full(&cx), index.full(&cx)]);
        assert_eq!(
            [0, 1, 2, 3].map(|x| root.contains(&cx, &[x])),
            [true, false, false, true]
        );
        root.release(&cx);
    }
}

// --- membership and counting ----

#[test]
fn contains_and_count_cover_multiword_and_skipped_levels() {
    let (mut cx, [a, _]) = tiny();
    let wide = cx.bind("sparse", ScalarSort::bv(66));
    let index = Index::with_capacity(&cx, &[a, wide, a], 3, 2);
    let root = index.values(&cx, 1, &[7, 1], &[index.full(&cx)]);
    assert!(root.contains(&cx, &[3, 7, 1, 0]));
    assert!(!root.contains(&cx, &[3, 7, 0, 0]));
    assert_eq!(root.count(&cx), 16);
    assert_eq!(index.full(&cx).count(&cx), Count::from_digits(vec![0, 64]));
    let last = index.values(&cx, 2, &[1], &[index.full(&cx)]);
    assert_eq!(last.count(&cx), Count::from_digits(vec![0, 16]));

    for words in [&[3, 7, 1][..], &[3, 7, 1, 0, 0]] {
        rejects("one encoded value is required per index level", || {
            root.contains(&cx, words);
        });
    }
    rejects("outside its index level's sort", || {
        last.contains(&cx, &[0, 7, 4, 1]);
    });
    rejects("outside its index level's sort", || {
        index.empty(&cx).contains(&cx, &[0, 7, 1, 4]);
    });
    let unit = Index::with_capacity(&cx, &[], 2, 0);
    assert_eq!(unit.full(&cx).count(&cx), 1);
    assert_eq!(unit.empty(&cx).count(&cx), 0);
    assert!(unit.full(&cx).contains(&cx, &[]));
    assert!(!unit.empty(&cx).contains(&cx, &[]));
    for root in [root, last] {
        root.release(&cx);
    }
}

#[test]
fn count_adjusts_a_shared_suffix_for_skipped_levels() {
    let (cx, [a, b]) = tiny();
    let index = Index::with_capacity(&cx, &[a, b, a, b], 8, 16);
    let last = index.values(&cx, 3, &[2], &[index.full(&cx)]);
    let middle = index.values(&cx, 1, &[1], std::slice::from_ref(&last));
    let children = [last, middle];
    let root = index.values(&cx, 0, &[0, 1], &children);
    for child in children {
        child.release(&cx);
    }
    // The first key leaves two positions free. The second leaves one free.
    assert_eq!(root.count(&cx), 16 + 4);
    root.release(&cx);
}

#[test]
fn a_shared_suffix_is_counted_once_across_independent_positions() {
    for (cx, index, backend) in reentrant_indexes(3, 8, 16) {
        let last = index.values(&cx, 2, &[2], &[index.full(&cx)]);
        let middle = index.values(&cx, 1, &[1], std::slice::from_ref(&last));
        let children = [last, middle];
        let root = index.values(&cx, 0, &[0, 1], &children);
        for child in children {
            child.release(&cx);
        }
        let before = backend.calls().refine;
        assert_eq!(root.count(&cx), 5);
        assert_eq!(backend.calls().refine - before, 3);
        let complement = root.not(&cx);
        assert_eq!(complement.count(&cx), 59);
        for x in 0..4 {
            for y in 0..4 {
                for z in 0..4 {
                    let expected = z == 2 && (x == 0 || (x == 1 && y == 1));
                    assert_eq!(root.contains(&cx, &[x, y, z]), expected);
                    assert_eq!(complement.contains(&cx, &[x, y, z]), !expected);
                }
            }
        }
        for root in [root, complement] {
            root.release(&cx);
        }
    }
}

#[test]
fn counting_survives_same_index_collection_during_cell_construction() {
    for (cx, index, backend) in reentrant_indexes(2, 5, 8) {
        let cx = Arc::new(cx);
        // The first nonterminal is garbage. The retained parent and its
        // suffix fill the other two slots, so the callback forces collection.
        point(&cx, index, 3).release(&cx);
        let suffix = index.values(&cx, 1, &[2], &[index.full(&cx)]);
        let root = index.values(&cx, 0, &[1], std::slice::from_ref(&suffix));
        suffix.release(&cx);
        let nested = index;
        let nested_cx = Arc::clone(&cx);
        let observer = backend.clone();
        reentrant::ON_CELL.set(Some(Box::new(move || {
            let before = observer.calls().dec_refs;
            let other = point(&nested_cx, nested, 0);
            assert!(observer.calls().dec_refs > before);
            assert!(other.contains(&nested_cx, &[0, 3]));
            other.release(&nested_cx);
        })));
        assert_eq!(root.count(&cx), 1);
        assert!(reentrant::ON_CELL.take().is_none());
        assert_members(&cx, &root, |x, y| x == 1 && y == 2);
        root.release(&cx);
        drop(cx);
        assert_eq!(backend.refs(), []);
    }
}

// --- Boolean operations ----

#[test]
fn alignment_can_apply_a_boolean_operation_in_an_independent_index() {
    for (cx, index, backend) in reentrant_indexes(1, 8, 16) {
        let mgr = index.manager(&cx, 0);
        let (empty, full) = (index.empty(&cx), index.full(&cx));
        let at = |key: u64| {
            let p = scalar(cx.resolve(mgr), &[key]);
            index.cases(&cx, 0, &empty, &[((mgr, *p), &full)])
        };
        let (a, b) = (at(1), at(3));
        let before = backend.calls().align;
        for _ in 0..2 {
            let union = a.apply(&cx, BoolOp::Or, &b);
            assert_eq!(backend.calls().align - before, 1);
            assert_eq!(
                [0, 1, 2, 3].map(|x| union.contains(&cx, &[x])),
                [false, true, false, true]
            );
            union.release(&cx);
        }
        a.release(&cx);
        b.release(&cx);
    }
}

#[test]
fn mixed_boolean_operations_preserve_tuple_correlations() {
    let (cx, [a, b]) = tiny();
    for [a, b] in [[a, b], [b, a]] {
        let index = Index::with_capacity(&cx, &[a, b], 3, 4);
        let (empty, full) = (index.empty(&cx), index.full(&cx));
        let end = index.values(&cx, 1, &[0, 3], &[full.retain(&cx), full.retain(&cx)]);
        let middle = index.values(&cx, 1, &[1, 2], &[full.retain(&cx), full.retain(&cx)]);
        let p = index.cases(
            &cx,
            0,
            &empty,
            &[
                ((a, *scalar(cx.resolve(a), &[0, 2])), &end),
                ((a, *scalar(cx.resolve(a), &[1])), &middle),
            ],
        );
        let children = [middle, full.retain(&cx)];
        let q = index.values(&cx, 0, &[0, 1], &children);
        for child in children {
            child.release(&cx);
        }
        let r = index.values(&cx, 1, &[1, 3], &[full.retain(&cx), full]);
        let in_p = |x, y| match x {
            0 | 2 => y == 0 || y == 3,
            1 => y == 1 || y == 2,
            _ => false,
        };
        let in_q = |x, y| x == 1 || (x == 0 && (y == 1 || y == 2));
        assert_members(&cx, &p, in_p);
        assert_members(&cx, &q, in_q);
        for op in [BoolOp::And, BoolOp::Or, BoolOp::Xor, BoolOp::AndNot] {
            let result = p.apply(&cx, op, &q);
            assert_members(&cx, &result, |x, y| match op {
                BoolOp::And => in_p(x, y) && in_q(x, y),
                BoolOp::Or => in_p(x, y) || in_q(x, y),
                BoolOp::Xor => in_p(x, y) != in_q(x, y),
                BoolOp::AndNot => in_p(x, y) && !in_q(x, y),
            });
            result.release(&cx);
        }
        let empty = p.apply(&cx, BoolOp::Xor, &p);
        assert!(empty.is_empty(&cx));
        let complement = p.not(&cx);
        assert_members(&cx, &complement, |x, y| !in_p(x, y));
        let left = p.apply(&cx, BoolOp::AndNot, &r);
        assert_members(&cx, &left, |x, y| in_p(x, y) && y != 1 && y != 3);
        let right = r.apply(&cx, BoolOp::AndNot, &p);
        assert_members(&cx, &right, |x, y| (y == 1 || y == 3) && !in_p(x, y));
        for root in [end, p, q, r, empty, complement, left, right] {
            root.release(&cx);
        }
    }
}

#[test]
fn boolean_memo_expires_when_switching_stores() {
    let (cx, [_, a]) = tiny();
    let first = Index::with_capacity(&cx, &[a], 5, 8);
    let second = Index::with_capacity(&cx, &[a, a], 5, 8);
    let x = point(&cx, first, 0);
    let y = point(&cx, first, 1);
    let old = x.apply(&cx, BoolOp::Or, &y);

    // The stores share their first function manager and have three nonterminal
    // slots each. Only the index store distinguishes these memo keys.
    let p = point(&cx, second, 2);
    let q = point(&cx, second, 3);
    let decoy = point(&cx, second, 0);
    let union = p.apply(&cx, BoolOp::Or, &q);
    assert_members(&cx, &union, |x, _| x >= 2);
    for root in [x, y, old, p, q, decoy, union] {
        root.release(&cx);
    }
}

#[test]
fn boolean_memo_expires_when_index_maintenance_recycles_a_node() {
    let (cx, [_, a]) = tiny();
    let index = Index::with_capacity(&cx, &[a], 5, 8);
    let x = point(&cx, index, 0);
    let y = point(&cx, index, 1);
    x.apply(&cx, BoolOp::Or, &y).release(&cx);

    // The union is the sole reclaimable node. Its slot now names another
    // set while both operands are still live.
    let other = point(&cx, index, 2);
    let union = x.apply(&cx, BoolOp::Or, &y);
    assert_eq!(
        [0, 1, 2, 3].map(|v| union.contains(&cx, &[v])),
        [true, true, false, false]
    );
    assert_eq!(union.count(&cx), 2);
    for root in [x, y, other, union] {
        root.release(&cx);
    }
}

#[test]
fn deep_counts_and_complements_fit_a_two_mib_stack() {
    let levels = if cfg!(miri) { 8 } else { 8192 };
    let mut cx = Context::empty();
    cx.register_backend("sparse", SparseStore::with_capacity(8, 16, 1));
    let a = cx.bind("sparse", ScalarSort::bool());
    thread::Builder::new()
        .stack_size(2 * 1024 * 1024)
        .spawn(move || {
            let index = Index::with_capacity(&cx, &vec![a; levels], 2 + 2 * levels, 4 * levels);
            let mut root = index.full(&cx);
            for i in (0..levels).rev() {
                let next = index.values(&cx, i, &[1], std::slice::from_ref(&root));
                root.release(&cx);
                root = next;
            }

            assert_eq!(root.count(&cx), 1);
            let complement = root.not(&cx);
            let mut tuple = vec![1; levels];
            assert!(!complement.contains(&cx, &tuple));
            tuple[levels - 1] = 0;
            assert!(complement.contains(&cx, &tuple));
            assert_eq!(
                complement.count(&cx) + Count::from(1),
                Count::from(1).shift(levels as u64)
            );
            root.release(&cx);
            complement.release(&cx);
        })
        .unwrap()
        .join()
        .unwrap_or_else(|p| resume_unwind(p));
}

// --- ownership ----

#[test]
fn a_retained_root_keeps_its_descendants_through_growth() {
    let (cx, [a, b]) = tiny();
    let saved = {
        let index = Index::with_capacity(&cx, &[a, b], 3, 2);
        let suffix = index.values(&cx, 1, &[2], &[index.full(&cx)]);
        let parent = index.values(&cx, 0, &[1], std::slice::from_ref(&suffix));
        suffix.release(&cx);
        let retained = parent.retain(&cx);
        parent.release(&cx);
        retained
    };
    let index = saved.index();
    let other = index.values(&cx, 1, &[3], &[index.full(&cx)]);
    assert_members(&cx, &saved, |x, y| x == 1 && y == 2);
    assert_members(&cx, &other, |_, y| y == 3);
    for root in [saved, other] {
        root.release(&cx);
    }
}

#[test]
fn rejecting_a_backward_child_releases_its_partition() {
    for (cx, index, backend) in reentrant_indexes(2, 8, 16) {
        let child = point(&cx, index, 1);
        let id = index.manager(&cx, 1);
        let held = scalar(cx.resolve(id), &[1]);
        let p = (id, *held);
        let before = backend.refs();
        rejects("index child must follow its parent level", || {
            drop(index.cases(&cx, 1, &index.empty(&cx), &[(p, &child)]));
        });
        assert_eq!(backend.refs(), before);
        rejects("index child must follow its parent level", || {
            drop(index.values(&cx, 1, &[1], std::slice::from_ref(&child)));
        });
        assert_eq!(backend.refs(), before);
        child.release(&cx);
    }
}

#[test]
fn boolean_operations_release_their_temporary_partitions() {
    for (cx, index, backend) in reentrant_indexes(2, 8, 16) {
        let full = index.full(&cx);
        let suffix = index.values(&cx, 1, &[2], std::slice::from_ref(&full));
        let a = index.values(&cx, 0, &[1], std::slice::from_ref(&suffix));
        suffix.release(&cx);
        let b = index.values(&cx, 0, &[3], &[full]);
        // And collapses, Or keeps the aligned partition, Xor finds the
        // published union, and AndNot coarsens. The complement reuses
        // each operand partition.
        for op in [BoolOp::And, BoolOp::Or, BoolOp::Xor, BoolOp::AndNot] {
            a.apply(&cx, op, &b).release(&cx);
        }
        a.not(&cx).release(&cx);
        a.release(&cx);
        b.release(&cx);
        drop(cx);
        assert_eq!(backend.refs(), []);
    }
}

#[test]
fn counting_releases_each_selected_scalar_cell() {
    for (cx, index, backend) in reentrant_indexes(1, 3, 4) {
        let root = point(&cx, index, 1);
        let before = backend.refs();
        assert_eq!(root.count(&cx), 1);
        assert_eq!(backend.refs(), before);
        root.release(&cx);
    }
}

#[test]
fn a_backend_panic_during_insertion_releases_pending_children() {
    use sra::rel::{Rel, Universe};
    use sra::row::Row;

    for (cx, index, backend) in reentrant_indexes(2, 5, 8) {
        let row = Row::new(&cx, cx.sorts().bv(2), [index.manager(&cx, 0)].into(), 0);
        let mut seed = point(&cx, index, 3);
        let mut rel = Rel::build(&cx, row.clone(), row, Universe::Binary, &mut seed);
        // Two suffixes have been built when the third scalar construction fails.
        reentrant::FAIL_ON_KEY.set(Some(3));
        rejects("scalar construction failed", || {
            rel.insert_rows(&cx, [(0u8, 0u8), (1, 1), (2, 3)]);
        });
        assert_eq!(backend.refs().len(), 3);
        // The nonterminal slots are full. This allocation collects both
        // abandoned suffixes before the context drops.
        let root = point(&cx, index, 2);
        assert_eq!(backend.refs().len(), 2);
        // The failed insertion left the previous root installed.
        assert_members(&cx, rel.root(), |x, _| x == 3);
        root.release(&cx);
        rel.release(&cx);
    }
}

#[test]
fn row_batch_retains_each_native_predicate_until_construction() {
    use sra::rel::Rel;
    use sra::row::Row;

    for (cx, index, backend) in reentrant_indexes(1, 3, 4) {
        let id = index.manager(&cx, 0);
        let mgr = cx.resolve(id);
        let row = Row::new(&cx, cx.sorts().bv(2), [id].into(), 0);
        let mut rel = Rel::new_set(&cx, row);
        for fail in [true, false] {
            let mut previous = None;
            let mut values = [[1, 2].as_slice(), &[3]].into_iter();
            let rows = std::iter::from_fn(|| {
                if let Some(f) = previous.take() {
                    mgr.dec_ref(f);
                }
                if let Some(words) = values.next() {
                    let f = mgr.set(words);
                    previous = Some(f);
                    return Some((id, f));
                }
                // The batch alone owns the two inputs after the iterator releases them.
                assert_eq!(backend.refs().len(), 2);
                assert!(!fail, "input failed after two rows");
                None
            });
            if fail {
                rejects("input failed after two rows", || rel.insert_rows(&cx, rows));
                assert!(rel.is_empty(&cx));
                assert!(backend.refs().is_empty());
            } else {
                rel.insert_rows(&cx, rows);
                assert_eq!(
                    [0u8, 1, 2, 3].map(|x| rel.contains(&cx, x)),
                    [false, true, true, true]
                );
            }
        }
        rel.release(&cx);
        drop(cx);
        assert!(backend.refs().is_empty());
    }
}

#[test]
fn inserting_again_releases_the_previous_root_before_teardown() {
    use sra::rel::Rel;
    use sra::row::Row;

    for (cx, index, backend) in reentrant_indexes(1, 5, 8) {
        let row = Row::new(&cx, cx.sorts().bv(2), [index.manager(&cx, 0)].into(), 0);
        let mut rel = Rel::new_set(&cx, row);
        rel.insert(&cx, 1u8);
        let [old] = backend.refs()[..] else {
            panic!("the first point must own one partition");
        };
        rel.insert(&cx, 2u8);

        // The two points and their union fill the three nonterminal slots.
        // Allocating a fourth node collects the superseded point.
        assert!(backend.refs().contains(&old));
        let releases = backend.calls().dec_refs;
        let pressure = point(&cx, index, 3);
        assert!(backend.calls().dec_refs > releases);
        assert!(!backend.refs().contains(&old));
        assert_eq!(
            [0u8, 1, 2, 3].map(|x| rel.contains(&cx, x)),
            [false, true, true, false]
        );
        pressure.release(&cx);
        rel.release(&cx);
    }
}

#[test]
fn final_release_reclaims_a_node_and_teardown_releases_a_surviving_relation() {
    use sra::rel::{Rel, Universe};
    use sra::row::Row;

    for (cx, index, backend) in reentrant_indexes(1, 3, 2) {
        let row = Row::new(&cx, cx.sorts().bv(2), [index.manager(&cx, 0)].into(), 0);
        let materialize = |x| {
            let mut native = point(&cx, index, x);
            Rel::build(&cx, row.clone(), row.clone(), Universe::Set, &mut native)
        };

        // Two terminals leave one slot for the first point. Its partition
        // can be reclaimed during the next allocation after the last retain
        // is released.
        let first = materialize(1);
        let a = first.root().retain(&cx);
        let b = first.root().retain(&cx);
        first.release(&cx);
        a.release(&cx);
        assert!(b.contains(&cx, &[1]));
        let old = backend.refs();
        assert_eq!(old.len(), 1);
        let releases = backend.calls().dec_refs;
        b.release(&cx);

        let survivor = materialize(3);
        assert!(backend.calls().dec_refs > releases);
        assert_ne!(backend.refs(), old);
        assert_eq!(backend.refs().len(), 1);
        assert!(survivor.contains(&cx, 3u8));
        assert!(!survivor.contains(&cx, 1u8));
        // Both unreleased handles keep their partitions across later allocations.
        let abandoned = point(&cx, index, 2);
        let next = materialize(0);
        assert_eq!(backend.refs().len(), 3);
        assert!(survivor.contains(&cx, 3u8));
        next.release(&cx);

        drop(cx);
        assert!(backend.refs().is_empty());
        drop((survivor, abandoned));
        assert!(backend.refs().is_empty());
    }
}

#[test]
fn dropping_the_context_releases_registered_partitions() {
    for (cx, index, backend) in reentrant_indexes(1, 3, 4) {
        let root = point(&cx, index, 1);
        assert!(root.contains(&cx, &[1]));
        root.release(&cx);
        assert_eq!(backend.refs().len(), 1);
        drop(cx);
        assert!(backend.refs().is_empty());
    }
}

#[test]
fn context_teardown_releases_partitions_after_index_maintenance_panics() {
    for (cx, index, backend) in reentrant_indexes(1, 4, 8) {
        let live = point(&cx, index, 0);
        let remaining = backend.refs();
        assert_eq!(remaining.len(), 1);
        point(&cx, index, 1).release(&cx);

        // The third point forces collection of the second while the first is live.
        reentrant::PANIC_AFTER_RELEASE.set(true);
        rejects("partition release failed", || {
            point(&cx, index, 2).release(&cx)
        });
        // Ordinary root release still needs admission to the poisoned index.
        rejects("maintenance must not have panicked", || live.release(&cx));
        assert_eq!(backend.refs(), remaining);

        drop(cx);
        assert!(backend.refs().is_empty());
    }
}

#[test]
fn collection_and_destruction_release_one_partition_per_node() {
    for (cx, index, backend) in reentrant_indexes(1, 3, 4) {
        let old = point(&cx, index, 1);
        let first = backend.refs();
        assert_eq!(first.len(), 1);
        let duplicate = point(&cx, index, 1);
        assert_eq!(backend.refs(), first);
        // Overlapping cases agree only when both designate the same root.
        let all = (index.manager(&cx, 0), Function::TRUE);
        let common = index.cases(&cx, 0, &old, &[(all, &old), (all, &duplicate)]);
        assert!(common.contains(&cx, &[1]));
        old.release(&cx);
        duplicate.release(&cx);
        common.release(&cx);
        assert_eq!(backend.refs(), first);

        // The only nonterminal slot holds the unreferenced node. Its new
        // partition is built before collection releases the old one.
        let next = point(&cx, index, 2);
        let second = backend.refs();
        assert_eq!(second.len(), 1);
        assert_ne!(first, second);
        assert!(next.contains(&cx, &[2]));
        next.release(&cx);
        drop(cx);
        assert_eq!(backend.refs(), []);
    }
}

#[test]
fn concurrent_equal_nodes_retain_the_winner_through_collection() {
    for (cx, index, backend) in reentrant_indexes(1, 4, 8) {
        let barrier = Barrier::new(2);
        let build = || {
            barrier.wait();
            point(&cx, index, 1)
        };
        let (a, b) = thread::scope(|scope| {
            let worker = scope.spawn(build);
            let b = build();
            (worker.join().unwrap_or_else(|p| resume_unwind(p)), b)
        });
        // A sequential hit owns one partition. A second publication owns
        // the same partition until collection removes the losing candidate.
        let refs = backend.refs();
        assert!((1..=2).contains(&refs.len()));
        assert!(refs.iter().all(|&f| f == refs[0]));
        let all = (index.manager(&cx, 0), Function::TRUE);
        index
            .cases(&cx, 0, &a, &[(all, &a), (all, &b)])
            .release(&cx);
        let p = point(&cx, index, 2);
        let q = point(&cx, index, 3);
        assert_eq!(backend.refs().len(), 3);
        assert!(a.contains(&cx, &[1]));
        assert!(b.contains(&cx, &[1]));
        q.release(&cx);
        for root in [p, a, b] {
            root.release(&cx);
        }
        drop(cx);
        assert_eq!(backend.refs(), []);
    }
}

#[test]
fn partition_releases_batch_by_binding_and_preserve_repeated_tokens() {
    for collect in [false, true] {
        let [left, right] = reentrant_backends();
        let mut cx = Context::empty();
        cx.register_backend("left", left.clone());
        cx.register_backend("right", right.clone());
        let a = cx.bind("left", BV2);
        let b = cx.bind("right", BV2);
        let index = Index::with_capacity(&cx, &[b, a, b], 5, 8);
        let mut root = index.full(&cx);
        for i in (0..3).rev() {
            let next = index.values(&cx, i, &[1], std::slice::from_ref(&root));
            root.release(&cx);
            root = next;
        }
        let refs = right.refs();
        assert_eq!(refs.len(), 2);
        assert_eq!(refs[0], refs[1]);
        assert_eq!(left.refs().len(), 1);
        root.release(&cx);

        if collect {
            let next = point(&cx, index, 2);
            assert_eq!((left.calls().dec_refs, right.calls().dec_refs), (1, 1));
            assert_eq!(left.refs(), []);
            assert_eq!(right.refs().len(), 1);
            assert!(next.contains(&cx, &[2, 0, 3]));
            next.release(&cx);
        }

        drop(cx);
        assert_eq!(
            (left.calls().dec_refs, right.calls().dec_refs),
            (1, 1 + usize::from(collect))
        );
        assert_eq!(left.refs(), []);
        assert_eq!(right.refs(), []);
    }
}
