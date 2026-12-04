//! Checks for stored relations: construction and lookup, the native Boolean
//! algebra on one index, and batch loading.
//!
//! The `rows` fixture reads back every ground row of a relation over one-word
//! columns by exhaustive membership, and `pairs` is its binary view. The `set`
//! fixture builds a 4-bit set over a bound row, and `Arg` mixes ground values
//! and predicates in one batch.

use std::collections::BTreeSet;
use std::panic::{AssertUnwindSafe, catch_unwind};

use sra::backend::BoolOp;
use sra::backend::Function;
use sra::bdd::BddStore;
use sra::context::Context;
use sra::context::ManagerId;
use sra::index::Index;
use sra::rel::{Rel, Universe};
use sra::row::{Domain, IntoRow, Row, RowRef, RowSink};
use sra::sparse::SparseStore;
use sra::util::count::Count;

/// A context with small scalar stores for loading and counting.
fn tiny() -> Context {
    let mut cx = Context::empty();
    cx.register_backend("bdd", BddStore::with_capacity(8, 16, 1));
    cx.register_backend("sparse", SparseStore::with_capacity(8, 16, 1));
    cx
}

/// A bound row of the bit-vector sort of width `w`.
fn bv(cx: &mut Context, w: u32) -> Row {
    let sort = cx.sorts().bv(w);
    Row::bind(cx, sort)
}

/// Small native arenas exercise collection during relation operations.
fn new_set(cx: &Context, row: Row) -> Rel {
    Index::with_capacity(cx, row.managers(), 8, 16);
    Rel::new_set(cx, row)
}

fn binary_rel(cx: &Context, domain: Row, range: Row) -> Rel {
    Index::with_capacity(cx, Row::product(cx, &[&domain, &range]).managers(), 8, 16);
    Rel::new(cx, domain, range)
}

/// A 4-bit set holding `values`, over the already bound row `four`.
fn set(cx: &Context, four: &Row, values: impl IntoIterator<Item = u8>) -> Rel {
    let mut s = new_set(cx, four.clone());
    s.insert_rows(cx, values);
    s
}

/// Every ground row of a relation over one-word columns, by membership
/// alone.
fn rows(cx: &Context, rel: &Rel) -> BTreeSet<Vec<u64>> {
    let index = rel.root().index();
    let widths: Vec<u32> = (0..index.arity(cx))
        .map(|i| cx.resolve(index.manager(cx, i)).sort().bv_width().unwrap())
        .collect();
    let mut out = BTreeSet::new();
    let mut row = vec![0; widths.len()];
    loop {
        if rel.root().contains(cx, &row) {
            out.insert(row.clone());
        }
        let Some(i) = (0..row.len()).rev().find(|&i| row[i] + 1 < 1 << widths[i]) else {
            return out;
        };
        row[i] += 1;
        row[i + 1..].fill(0);
    }
}

/// The ground rows of a binary relation over 4-bit columns, as pairs.
fn pairs(cx: &Context, rel: &Rel) -> BTreeSet<(u64, u64)> {
    rows(cx, rel).into_iter().map(|r| (r[0], r[1])).collect()
}

/// One argument that is either a ground value, one or two words wide, or a
/// scalar predicate, so one batch mixes both.
enum Arg {
    Ground(u8),
    Wide([u64; 2]),
    Sym((ManagerId, Function)),
}

impl IntoRow for Arg {
    fn append(&self, row: RowRef<'_>, out: &mut impl RowSink) {
        match self {
            Self::Ground(v) => v.append(row, out),
            Self::Wide(w) => w.append(row, out),
            Self::Sym(p) => p.append(row, out),
        }
    }
}

// --- construction and lookup ----------------------------------------------

#[test]
#[should_panic(expected = "declaration belongs to another store")]
fn an_endpoint_with_a_foreign_empty_row_is_rejected() {
    struct Endpoint(Row);

    impl Domain for Endpoint {
        fn row(self, _: &Context) -> Row {
            self.0
        }
    }

    let other = tiny();
    let row = Row::of(&other, other.sorts().unit());
    let _ = Rel::new_set(&tiny(), Endpoint(row));
}

#[test]
fn a_loaded_relation_reads_back_through_its_index() {
    let mut cx = tiny();
    let four = bv(&mut cx, 4);
    let mut r = binary_rel(&cx, four.clone(), four);
    r.insert_rows(&cx, [(1_u8, 2_u8), (2, 3), (3, 1)]);
    assert_eq!(rows(&cx, &r), [vec![1, 2], vec![2, 3], vec![3, 1]].into());
    assert_eq!(r.count(&cx), 3);
    r.release(&cx);
}

#[test]
fn insert_and_contains_go_through_bound_records() {
    let mut cx = tiny();
    let t = cx
        .sorts()
        .record("T", &[("a", cx.sorts().bv(4)), ("b", cx.sorts().bv(8))]);
    cx.bind_field(cx.sorts().project(t, 1), "bdd");
    let four = bv(&mut cx, 4);
    let record = Row::bind(&mut cx, t);
    // A record set takes its members positionally.
    Index::with_capacity(&cx, record.managers(), 8, 16);
    let mut s = Rel::new_set(&cx, t);
    s.insert_rows(&cx, [(1_u8, 200_u8), (2, 3)]);
    assert!(s.contains(&cx, (1_u8, 200_u8)) && !s.contains(&cx, (1_u8, 3_u8)));
    assert_eq!(s.count(&cx), 2);
    // A record domain beside a scalar range flattens through a nested
    // tuple, and the constructor and the sort name the same columns.
    Index::with_capacity(&cx, Row::product(&cx, &[&record, &four]).managers(), 8, 16);
    let mut r = Rel::new(&cx, cx.sorts().constructor(t), four);
    r.insert(&cx, ((1_u8, 2_u8), 3_u8));
    assert!(r.contains(&cx, ((1_u8, 2_u8), 3_u8)) && !r.contains(&cx, ((1_u8, 2_u8), 4_u8)));
    assert_eq!(r.domain().managers(), record.managers());
    assert_eq!(r.root().index().arity(&cx), 3);
    for rel in [r, s] {
        rel.release(&cx);
    }
}

#[test]
fn unit_relations_hold_at_most_the_empty_row() {
    let mut cx = tiny();
    let sort = cx.sorts().unit();
    let unit = Row::bind(&mut cx, sort);
    let mut u = new_set(&cx, unit);
    assert!(u.is_empty(&cx) && !u.contains(&cx, ()));
    u.insert_rows(&cx, std::iter::empty::<()>());
    assert!(u.is_empty(&cx));
    u.insert(&cx, ());
    assert!(!u.is_empty(&cx) && u.contains(&cx, ()) && u.count(&cx) == 1);
    u.release(&cx);
}

#[test]
fn zero_column_batches_consume_and_validate_every_argument() {
    use std::cell::Cell;

    struct Unit(bool);

    impl IntoRow for Unit {
        fn append(&self, row: RowRef<'_>, out: &mut impl RowSink) {
            if self.0 {
                ().append(row, out);
            } else {
                0_u8.append(row, out);
            }
        }
    }

    let mut cx = tiny();
    let sort = cx.sorts().unit();
    let unit = Row::bind(&mut cx, sort);
    let mut rel = new_set(&cx, unit);
    let calls = Cell::new(0);
    let rejected = catch_unwind(AssertUnwindSafe(|| {
        rel.insert_rows(
            &cx,
            [true, true, false].into_iter().map(|valid| {
                calls.set(calls.get() + 1);
                Unit(valid)
            }),
        );
    }));
    assert!(rejected.is_err());
    assert_eq!(calls.get(), 3);
    assert!(rel.is_empty(&cx));
    calls.set(0);
    rel.insert_rows(
        &cx,
        (0..4).map(|_| {
            calls.set(calls.get() + 1);
        }),
    );
    assert_eq!(calls.get(), 4);
    assert_eq!(rel.count(&cx), 1);
    rel.release(&cx);
}

#[test]
fn zero_column_relations_preserve_their_declared_universe() {
    let mut cx = tiny();
    let empty = cx.sorts().record("Empty", &[]);
    let record = Row::bind(&mut cx, empty);
    let sort = cx.sorts().unit();
    let unit = Row::bind(&mut cx, sort);
    let mut set = new_set(&cx, record.clone());
    let mut binary = binary_rel(&cx, record.clone(), record);
    set.insert_rows(&cx, std::iter::empty::<()>());
    binary.insert_rows(&cx, std::iter::empty::<((), ())>());
    assert!(set.is_empty(&cx) && binary.is_empty(&cx));
    assert!(!set.contains(&cx, ()) && !binary.contains(&cx, ((), ())));
    set.insert(&cx, ());
    binary.insert(&cx, ((), ()));
    assert_eq!(set.count(&cx), 1);
    assert_eq!(binary.count(&cx), 1);
    assert!(catch_unwind(AssertUnwindSafe(|| set.contains(&cx, ((), ())))).is_err());
    assert!(catch_unwind(AssertUnwindSafe(|| binary.contains(&cx, ()))).is_err());
    for original in [&set, &binary] {
        let copy = original.retain(&cx);
        assert_eq!(copy.universe(), original.universe());
        assert_eq!(copy.count(&cx), 1);
        copy.release(&cx);
    }
    // Anonymous units normalize out of the binary argument product.
    let mut units = binary_rel(&cx, unit.clone(), unit);
    assert_eq!(units.universe(), Universe::Binary);
    assert!(units.is_empty(&cx));
    units.insert_rows(&cx, [(), ()]);
    assert!(units.contains(&cx, ()));
    assert_eq!(units.count(&cx), 1);
    for rel in [set, binary, units] {
        rel.release(&cx);
    }
}

// --- Boolean operations ---------------------------------------------------

#[test]
fn a_diagonal_and_a_set_take_complements_in_their_declared_universes() {
    let mut cx = tiny();
    let row = bv(&mut cx, 2);
    let a = row.managers()[0];
    Index::with_capacity(&cx, &[a], 8, 16);
    Index::with_capacity(&cx, &[a, a], 8, 16);
    let mut set = Rel::new_set(&cx, &row);
    let mut diagonal = Rel::new(&cx, &row, &row);
    set.insert_rows(&cx, [0_u8, 1]);
    diagonal.insert_rows(&cx, [(0_u8, 0_u8), (1, 1)]);
    let complement = Rel::build(
        &cx,
        row.clone(),
        row.clone(),
        Universe::Set,
        &mut set.root().not(&cx),
    );
    let off_diagonal = Rel::build(
        &cx,
        row.clone(),
        row,
        Universe::Binary,
        &mut diagonal.root().not(&cx),
    );
    for x in 0_u8..4 {
        assert_eq!(complement.contains(&cx, x), x >= 2);
        for y in 0_u8..4 {
            assert_eq!(off_diagonal.contains(&cx, (x, y)), x != y || x >= 2);
        }
    }
    assert_eq!(complement.count(&cx), 2);
    assert_eq!(off_diagonal.count(&cx), 14);
    for rel in [set, diagonal, complement, off_diagonal] {
        rel.release(&cx);
    }
}

#[test]
fn a_stored_relation_survives_binding_a_new_manager() {
    let mut cx = tiny();
    let row = bv(&mut cx, 4);
    let mut rel = set(&cx, &row, [1, 2]);
    let id = cx.bind("bdd", row.sort().scalar());
    assert_ne!(id, row.managers()[0]);
    rel.insert(&cx, 3u8);
    assert_eq!(rows(&cx, &rel), [vec![1], vec![2], vec![3]].into());
    rel.release(&cx);
}

#[test]
fn retaining_a_relation_preserves_its_snapshot_across_insertion() {
    let mut cx = tiny();
    let row = bv(&mut cx, 4);
    let mut rel = set(&cx, &row, [1, 2]);
    let old = rel.retain(&cx);
    rel.insert(&cx, 3u8);
    assert_eq!(rows(&cx, &rel), [vec![1], vec![2], vec![3]].into());
    rel.release(&cx);
    assert_eq!(rows(&cx, &old), [vec![1], vec![2]].into());
    old.release(&cx);
}

#[test]
fn stored_difference_builds_a_checked_snapshot() {
    let mut cx = tiny();
    let row = bv(&mut cx, 4);
    let a = set(&cx, &row, [1, 2]);
    let b = set(&cx, &row, [2, 3]);
    let mut delta = a.root().apply(&cx, BoolOp::AndNot, b.root());
    let result = Rel::build(&cx, row.clone(), row, Universe::Set, &mut delta);
    assert!(delta.is_empty(&cx));
    assert_eq!(rows(&cx, &result), [vec![1]].into());
    assert_eq!(rows(&cx, &a), [vec![1], vec![2]].into());
    for rel in [a, b, result] {
        rel.release(&cx);
    }
}

#[test]
fn rejected_build_keeps_the_native_reference() {
    let mut cx = tiny();
    let row = bv(&mut cx, 4);
    let id = row.managers()[0];
    let other = cx.bind("bdd", row.sort().scalar());
    let other = Row::new(&cx, row.sort(), [other].into(), 0);
    let name = cx.sorts().record("Named", &[("x", row.sort())]);
    let named = Row::new(&cx, name, [id].into(), 0);
    let mut foreign = tiny();
    let foreign_row = bv(&mut foreign, 4);
    let unit = Row::of(&foreign, foreign.sorts().unit());
    let index = Index::with_capacity(&cx, &[id], 3, 2);
    let mut native = index.values(&cx, 0, &[3], &[index.full(&cx)]);
    for (d, r, u) in [
        (&row, &row, Universe::Binary),
        (&row, &named, Universe::Set),
        (&row, &other, Universe::Set),
        (&other, &other, Universe::Set),
        (&row, &unit, Universe::Binary),
    ] {
        assert!(
            catch_unwind(AssertUnwindSafe(|| Rel::build(
                &cx,
                d.clone(),
                r.clone(),
                u,
                &mut native
            )))
            .is_err()
        );
        assert!(native.contains(&cx, &[3]));
    }
    assert!(
        catch_unwind(AssertUnwindSafe(|| Rel::build(
            &foreign,
            foreign_row.clone(),
            foreign_row,
            Universe::Set,
            &mut native,
        )))
        .is_err()
    );
    assert!(native.contains(&cx, &[3]));
    let result = Rel::build(&cx, row.clone(), row, Universe::Set, &mut native);
    assert!(result.contains(&cx, 3u8));
    result.release(&cx);
}

#[test]
fn scalar_words_cannot_spill_into_the_next_argument() {
    let mut cx = tiny();
    let byte = bv(&mut cx, 8);
    let mut r = binary_rel(&cx, byte.clone(), byte);
    r.insert(&cx, (1_u8, 2_u8));
    assert!(catch_unwind(AssertUnwindSafe(|| r.insert(&cx, ([3_u64, 4], [0_u64; 0])))).is_err());
    assert_eq!(r.count(&cx), 1);
    assert!(r.contains(&cx, (1_u8, 2_u8)));
    assert!(!r.contains(&cx, (3_u8, 4_u8)));
    r.release(&cx);
}

#[test]
fn wide_symbolic_insertion_fits_a_two_mib_stack() {
    let levels = if cfg!(miri) { 8 } else { 16_384 };
    let mut cx = tiny();
    let boolean = cx.sorts().bool();
    let sort = cx.sorts().product(std::iter::repeat_n(boolean, levels));
    let row = Row::bind(&mut cx, sort);
    let p = (row.managers()[0], Function::TRUE);
    let mut relation = new_set(&cx, row);
    std::thread::Builder::new()
        .stack_size(2 * 1024 * 1024)
        .spawn(move || {
            relation.insert(&cx, vec![&p; levels].as_slice());
            assert!(relation.root().contains(&cx, &vec![0; levels]));
            assert!(relation.root().contains(&cx, &vec![1; levels]));
            assert_eq!(relation.count(&cx), Count::from(1).shift(levels as u64));
            relation.release(&cx);
        })
        .unwrap()
        .join()
        .unwrap_or_else(|p| std::panic::resume_unwind(p));
}

#[test]
fn batches_sort_and_deduplicate_through_specialized_and_general_paths() {
    let mut cx = tiny();
    let four = bv(&mut cx, 4);
    let seventy = bv(&mut cx, 70);
    let sort = cx.sorts().product([cx.sorts().bv(4), cx.sorts().bv(4)]);
    let pair = Row::bind(&mut cx, sort);
    let s = set(&cx, &four, [3, 1, 3, 2, 1]);
    assert_eq!(rows(&cx, &s), [vec![1], vec![2], vec![3]].into());
    // Two one-word columns sort as flat two-word records.
    let mut two = binary_rel(&cx, four.clone(), four.clone());
    two.insert_rows(&cx, [(1_u8, 5_u8), (1, 2), (1, 5), (0, 9)]);
    assert_eq!(two.count(&cx), 3);
    assert!(
        two.contains(&cx, (1_u8, 2_u8))
            && two.contains(&cx, (1_u8, 5_u8))
            && !two.contains(&cx, (0_u8, 5_u8))
    );
    // One two-word column compares its high word first.
    let mut wide = new_set(&cx, seventy.clone());
    wide.insert_rows(&cx, [[5_u64, 32], [1, 0], [5, 32], [0, 1], [1, 1]]);
    assert_eq!(wide.count(&cx), 4);
    assert!(
        wide.contains(&cx, [5_u64, 32])
            && wide.contains(&cx, [0_u64, 1])
            && !wide.contains(&cx, [5_u64, 0])
    );
    // Three one-word columns, then four, which falls back to slice
    // comparison.
    let mut three = binary_rel(&cx, pair.clone(), four.clone());
    three.insert_rows(&cx, [(1_u8, 2_u8, 3_u8), (1, 2, 4), (1, 2, 3)]);
    assert_eq!(three.count(&cx), 2);
    assert!(three.contains(&cx, ((1_u8, 2_u8), 4_u8)));
    let mut fourfold = binary_rel(&cx, pair.clone(), pair);
    fourfold.insert_rows(&cx, [(1_u8, 2_u8, 3_u8, 4_u8), (0, 0, 0, 1), (1, 2, 3, 4)]);
    assert_eq!(fourfold.count(&cx), 2);
    assert!(fourfold.contains(&cx, (0_u8, 0_u8, 0_u8, 1_u8)));
    // A multi-word column beside a one-word column compares column by
    // column.
    let mut mixed = binary_rel(&cx, seventy, four.clone());
    mixed.insert_rows(
        &cx,
        [([1_u64, 0], 2_u8), ([1, 0], 1), ([0, 1], 2), ([1, 0], 2)],
    );
    assert_eq!(mixed.count(&cx), 3);
    assert!(mixed.contains(&cx, ([0_u64, 1], 2_u8)) && !mixed.contains(&cx, ([0_u64, 1], 1_u8)));
    // An empty batch contributes nothing.
    let mut none = new_set(&cx, four);
    none.insert_rows(&cx, std::iter::empty::<u8>());
    assert!(none.is_empty(&cx));
    for rel in [s, two, wide, three, fourfold, mixed, none] {
        rel.release(&cx);
    }
}

#[test]
fn multi_word_columns_order_ground_and_symbolic_rows_together() {
    let mut cx = tiny();
    let seventy = bv(&mut cx, 70);
    let id = seventy.managers()[0];
    let p = (id, cx.resolve(id).set(&[7, 0]));
    let mut r = new_set(&cx, seventy);
    // Rows that share only their low or only their high word stay distinct
    // beside a predicate's reserved span.
    r.insert_rows(
        &cx,
        [
            Arg::Wide([1, 0]),
            Arg::Sym(p),
            Arg::Wide([1, 1]),
            Arg::Wide([0, 1]),
        ],
    );
    cx.resolve(id).dec_ref(p.1);
    assert_eq!(r.count(&cx), 4);
    for w in [[1_u64, 0], [1, 1], [0, 1], [7, 0]] {
        assert!(r.contains(&cx, w));
    }
    assert!(!r.contains(&cx, [0_u64, 0]));
    r.release(&cx);
}

#[test]
fn symbolic_rows_keep_independent_coordinates_and_separate_correlations() {
    for backend in ["sparse", "bdd"] {
        let mut cx = tiny();
        let t = cx.sorts().record("T", &[("value", cx.sorts().bv(4))]);
        cx.bind_field(cx.sorts().project(t, 0), backend);
        let sort = cx.sorts().project(t, 0);
        let four = Row::bind(&mut cx, sort);

        let id = four.managers()[0];
        let mgr = cx.resolve(id);
        let p = (id, mgr.set(&[1, 2]));
        let q = (id, mgr.set(&[3, 4]));
        let a = (id, mgr.set(&[5, 6]));
        let b = (id, mgr.set(&[7, 8]));
        let mut same = binary_rel(&cx, four.clone(), four.clone());
        same.insert(&cx, (p, p));
        assert_eq!(pairs(&cx, &same), [(1, 1), (1, 2), (2, 1), (2, 2)].into());
        let mut separate = binary_rel(&cx, four.clone(), four);
        separate.insert_rows(&cx, [(p, q), (a, b)]);
        for (_, f) in [p, q, a, b] {
            mgr.dec_ref(f);
        }
        assert_eq!(
            pairs(&cx, &separate),
            [
                (1, 3),
                (1, 4),
                (2, 3),
                (2, 4),
                (5, 7),
                (5, 8),
                (6, 7),
                (6, 8)
            ]
            .into()
        );
        same.release(&cx);
        separate.release(&cx);
    }
}

#[test]
fn symbolic_and_ground_rows_share_one_batch() {
    let mut cx = tiny();
    let four = bv(&mut cx, 4);

    let id = four.managers()[0];
    let mgr = cx.resolve(id);
    let mut inputs = Vec::new();
    let mut some = |values: &[u64]| {
        let f = mgr.set(values);
        inputs.push(f);
        Arg::Sym((id, f))
    };
    let mut r = binary_rel(&cx, four.clone(), four.clone());
    r.insert_rows(
        &cx,
        [
            (Arg::Ground(1), Arg::Ground(2)),
            (Arg::Ground(1), Arg::Ground(3)),
            // One predicate reused across rows offers the same independent
            // choices each time.
            (some(&[1, 2]), Arg::Ground(5)),
            (some(&[1, 2]), Arg::Ground(6)),
            (some(&[3]), Arg::Ground(7)),
            // False predicates drop their rows in either column.
            (some(&[]), Arg::Ground(8)),
            (Arg::Ground(4), some(&[])),
            (Arg::Ground(9), some(&[10, 11])),
        ],
    );
    assert_eq!(
        pairs(&cx, &r),
        [
            (1, 2),
            (1, 3),
            (1, 5),
            (1, 6),
            (2, 5),
            (2, 6),
            (3, 7),
            (9, 10),
            (9, 11)
        ]
        .into()
    );
    // Three symbolic rows leave two pending unions, each with an exclusive value.
    let mut s = new_set(&cx, four);
    s.insert_rows(&cx, [some(&[4, 6]), some(&[6, 7]), some(&[8])]);
    mgr.dec_refs(&inputs);
    assert_eq!(rows(&cx, &s), [vec![4], vec![6], vec![7], vec![8]].into());
    for rel in [s, r] {
        rel.release(&cx);
    }
}
