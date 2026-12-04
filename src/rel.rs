//! Materialized sets and binary relations in a client-owned [`Context`].
//!
//! Each [`Rel`] owns one external reference into its physical index.
//! Insertion and [`Rel::build`] install finished native roots.

use std::cmp::Ordering;
use std::ops::Range;
use std::sync::Arc;

use crate::backend::{Function, FunctionGuard};
use crate::context::{self, Context, ManagerId, Root};
use crate::index::{Index, IndexRoot};
use crate::row::{self, Domain, IntoRow, Row, RowSink};
use crate::scalar::compare;
use crate::util::count::Count;

/// The declared coordinate universe and argument shape of a relation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Universe {
    /// A row subidentity, with both endpoints sharing each row coordinate.
    Set,
    /// A product of independent domain and range coordinates.
    Binary,
}

/// A stored binary relation over one index.
///
/// A subidentity over an n-column row stores n columns shared by both
/// endpoints. A general relation stores its domain columns followed by its
/// range columns. Every row position has its own coordinate. Additional
/// equalities live in the root, never in storage aliases. Retaining a
/// snapshot shares its immutable index root. Release it through
/// [`Self::release`]. Discarding it leaves its node reachable until context
/// teardown. Operations on an existing relation panic if `cx` is another
/// context.
///
/// Insertion and membership take one row for a set or the normalized product
/// of the domain and range for a binary relation. Anonymous products flatten,
/// the empty product contributes no components, and named records keep their
/// member grouping. A relation from unit to a record with two four-bit fields
/// takes `(1, 2)`.
#[must_use = "release a stored relation through its context"]
#[derive(Debug)]
pub struct Rel {
    /// The relation's independently releasable root snapshot.
    root: IndexRoot,
    /// The row used for packing and for the physical index layout.
    args: Row,
    /// The endpoint rows of a binary relation.
    ///
    /// A binary relation retains its two endpoints even when both are empty
    /// records. A set uses its argument row for both endpoints.
    endpoints: Option<Arc<(Row, Row)>>,
}

impl Rel {
    fn assemble(
        cx: &Context,
        domain: Row,
        range: Row,
        universe: Universe,
        finish: impl FnOnce(&Row) -> IndexRoot,
    ) -> Self {
        let (args, endpoints) = match universe {
            Universe::Binary => (
                Row::product(cx, &[&domain, &range]),
                Some(Arc::new((domain, range))),
            ),
            Universe::Set => {
                cx.sorts().check(domain.sort());
                cx.sorts().check(range.sort());
                assert!(
                    domain.sort() == range.sort() && domain.managers() == range.managers(),
                    "a set requires identical endpoint sorts and columns"
                );
                (domain, None)
            }
        };
        Self {
            root: finish(&args),
            args,
            endpoints,
        }
    }

    /// Transfers a finished physical root into a stored relation.
    ///
    /// This is the boundary where a natively built root, such as a Boolean
    /// combination of stored roots, becomes a relation. A native root
    /// carries its physical layout. The caller supplies its logical meaning,
    /// and distinct declarations may share a layout. A set stores the shared
    /// endpoint coordinates once. A binary relation stores the domain
    /// followed by the range. A successful transfer leaves the supplied root
    /// empty.
    ///
    /// Native Boolean operations check the shared physical layout. The
    /// caller checks the logical compatibility of both operands. Complement
    /// uses the entire declared universe, including tuples excluded by
    /// equalities in the root.
    ///
    /// # Panics
    ///
    /// Panics if an endpoint or root belongs to another context, the set
    /// endpoints differ, or the physical columns differ from the declared
    /// layout. The caller still owns the original root on failure.
    pub fn build(
        cx: &Context,
        domain: Row,
        range: Row,
        universe: Universe,
        root: &mut IndexRoot,
    ) -> Self {
        Self::assemble(cx, domain, range, universe, |args| {
            context::take_root(cx, root, args.managers())
        })
    }

    fn empty(cx: &Context, domain: Row, range: Row, universe: Universe) -> Self {
        Self::assemble(cx, domain, range, universe, |args| {
            Index::new(cx, args.managers()).empty(cx)
        })
    }

    /// The empty binary relation with independent domain and range rows.
    ///
    /// # Panics
    ///
    /// Panics if an endpoint belongs to another context or has an unbound leaf.
    pub fn new(cx: &Context, domain: impl Domain, range: impl Domain) -> Self {
        Self::empty(cx, domain.row(cx), range.row(cx), Universe::Binary)
    }

    /// The empty subidentity over one bound row.
    ///
    /// Both endpoints name the same columns.
    ///
    /// # Panics
    ///
    /// Panics if the row belongs to another context or has an unbound leaf.
    pub fn new_set(cx: &Context, row: impl Domain) -> Self {
        let row = row.row(cx);
        Self::empty(cx, row.clone(), row, Universe::Set)
    }

    /// The retained tuple set in its physical index.
    pub const fn root(&self) -> &IndexRoot {
        &self.root
    }

    /// The bound domain row.
    pub fn domain(&self) -> &Row {
        self.endpoints.as_deref().map_or(&self.args, |(d, _)| d)
    }

    /// The bound range row.
    pub fn range(&self) -> &Row {
        self.endpoints.as_deref().map_or(&self.args, |(_, r)| r)
    }

    /// The declared coordinate universe.
    pub const fn universe(&self) -> Universe {
        if self.endpoints.is_some() {
            Universe::Binary
        } else {
            Universe::Set
        }
    }

    /// The exact cardinality of the stored pair set.
    pub fn count(&self, cx: &Context) -> Count {
        self.root.count(cx)
    }

    /// Whether the relation holds nothing.
    #[inline(always)]
    pub fn is_empty(&self, cx: &Context) -> bool {
        self.root.is_empty(cx)
    }

    /// Whether a ground row or pair belongs to this relation.
    ///
    /// The root checks any coordinate equalities.
    ///
    /// # Panics
    ///
    /// Panics if `args` does not match the argument row in shape or sorts, or
    /// holds a predicate.
    pub fn contains(&self, cx: &Context, args: impl IntoRow) -> bool {
        let mut logical = Vec::new();
        row::append(cx, args, &self.args, &mut logical);
        self.root.contains(cx, &logical)
    }

    /// Adds one row through [`Self::insert_rows`].
    ///
    /// # Panics
    ///
    /// Panics as [`Self::insert_rows`] does.
    #[inline(always)]
    pub fn insert(&mut self, cx: &Context, args: impl IntoRow) {
        self.insert_rows(cx, std::iter::once(args));
    }

    /// Adds rows built from values and scalar predicates.
    ///
    /// Subidentities contribute their row once; each scalar uses its exact
    /// word count and record members pack in declaration order. A predicate
    /// supplies independent choices for its column, even when reused. Each row
    /// is a Cartesian product; complete products union without mixing
    /// separate rows' correlations. The batch shares sorting, duplicate
    /// removal, and equal prefixes before it is unioned once.
    ///
    /// # Panics
    ///
    /// Panics if a row does not match the argument row in shape or sorts.
    /// Each predicate must belong to its destination column's function manager.
    /// A panic while reading rows or building the replacement leaves the
    /// previous root installed.
    pub fn insert_rows(&mut self, cx: &Context, rows: impl IntoIterator<Item = impl IntoRow>) {
        struct Batch<'a> {
            cx: &'a Context,
            words: Vec<u64>,
            predicates: Vec<(usize, FunctionGuard<'a>)>,
        }
        impl RowSink for Batch<'_> {
            fn words(&mut self) -> &mut Vec<u64> {
                &mut self.words
            }
            fn predicate(&mut self, offset: usize, id: ManagerId, f: Function) {
                self.predicates
                    .push((offset, FunctionGuard::retain(self.cx.resolve(id), f)));
            }
        }
        impl Batch<'_> {
            fn predicate_at(&self, offset: usize) -> Option<Function> {
                self.predicates
                    .binary_search_by_key(&offset, |(i, _)| *i)
                    .ok()
                    .map(|i| self.predicates[i].1.function())
            }

            fn compare(&self, a: usize, b: usize, c: &Range<usize>) -> Ordering {
                match (
                    self.predicate_at(a + c.start),
                    self.predicate_at(b + c.start),
                ) {
                    (None, None) => compare(
                        &self.words[a + c.start..a + c.end],
                        &self.words[b + c.start..b + c.end],
                    ),
                    (Some(p), Some(q)) => p.cmp(&q),
                    (None, Some(_)) => Ordering::Less,
                    (Some(_), None) => Ordering::Greater,
                }
            }
        }

        let mut batch = Batch {
            cx,
            words: Vec::new(),
            predicates: Vec::new(),
        };
        if !row::append_rows(cx, rows, &self.args, &mut batch) {
            return;
        }
        // The word range of each column.
        let mut spans = Vec::with_capacity(self.args.managers().len());
        let mut stride = 0;
        for &id in self.args.managers() {
            let words = cx.resolve(id).sort().words();
            spans.push(stride..stride + words);
            stride += words;
        }
        // Each column compares its little-endian words from the most
        // significant. Where every column is one word wide and no column
        // carries a predicate, that order is the rows' word order, so one
        // slice comparison replaces the per-column search and slice pair.
        let flat = batch.predicates.is_empty() && spans.iter().all(|c| c.len() == 1);

        /// The offsets of distinct flat `W`-word rows, sorted in place.
        ///
        /// Comparisons read each record directly instead of chasing offsets.
        fn sorted<const W: usize>(words: &mut [u64]) -> Vec<usize> {
            let records = words.as_chunks_mut::<W>().0;
            records.sort_unstable();
            records
                .iter()
                .enumerate()
                .filter(|&(i, record)| i == 0 || record != &records[i - 1])
                .map(|(i, _)| i * W)
                .collect()
        }
        let offsets: Vec<usize> = match (flat, stride) {
            (_, 0) => vec![0],
            (true, 1) => sorted::<1>(&mut batch.words),
            (true, 2) => sorted::<2>(&mut batch.words),
            (true, 3) => sorted::<3>(&mut batch.words),
            _ => {
                let compare_rows = |a: usize, b: usize| {
                    if flat {
                        batch.words[a..a + stride].cmp(&batch.words[b..b + stride])
                    } else {
                        spans
                            .iter()
                            .map(|c| batch.compare(a, b, c))
                            .find(|order| order.is_ne())
                            .unwrap_or(Ordering::Equal)
                    }
                };
                let mut distinct: Vec<usize> = (0..batch.words.len()).step_by(stride).collect();
                distinct.sort_unstable_by(|&a, &b| compare_rows(a, b));
                distinct.dedup_by(|a, b| compare_rows(*a, *b).is_eq());
                distinct
            }
        };

        /// A column's pending key and the buffers for its completed children.
        ///
        /// Each column reuses its buffers across prefixes. Its remaining rows
        /// resume after the child of the pending key has been built.
        #[derive(Default)]
        struct Frame<'a, 's> {
            rest: &'a [usize],
            key: &'a [u64],
            predicate: Option<Function>,
            keys: Vec<u64>,
            children: Vec<Root<'s>>,
            /// A binary counter of symbolic branches.
            ///
            /// Occupied slot `i` holds the union of `2^i` branches, so `k`
            /// branches of similar size cost `O(log k)` rounds of pairwise
            /// unions.
            branches: Vec<Option<Root<'s>>>,
        }

        impl<'s> Frame<'_, 's> {
            /// Adds a symbolic branch to the balanced union.
            #[inline(always)]
            fn push_branch(&mut self, mut value: Root<'s>) {
                for slot in &mut self.branches {
                    match slot.take() {
                        Some(left) => value = left.union(&value),
                        None => {
                            *slot = Some(value);
                            return;
                        }
                    }
                }
                self.branches.push(Some(value));
            }

            /// Unions the pending branches and ground points, emptying their buffers.
            fn finish(&mut self, roots: &Root<'s>, level: usize) -> Root<'s> {
                let points = (!self.keys.is_empty()).then(|| {
                    let points = roots.values(level, &self.keys, &self.children);
                    // Keep the children owned until values has retained the result.
                    self.keys.clear();
                    self.children.clear();
                    points
                });
                self.branches
                    .drain(..)
                    .rev()
                    .flatten()
                    // Union the points after every symbolic branch.
                    .chain(points)
                    .reduce(|a, b| a.union(&b))
                    .unwrap_or_else(|| roots.empty())
            }
        }

        context::extend_root(cx, &mut self.root, |roots| {
            let mut frames: Vec<_> = spans.iter().map(|_| Frame::default()).collect();
            let mut level = 0;
            let mut rows = offsets.as_slice();
            let contribution = loop {
                let child = if level == spans.len() {
                    roots.full()
                } else {
                    let span = &spans[level];
                    let frame = &mut frames[level];
                    if let Some((&first, tail)) = rows.split_first() {
                        let len = 1 + tail
                            .iter()
                            .take_while(|&&next| batch.compare(first, next, span).is_eq())
                            .count();
                        let (group, rest) = rows.split_at(len);
                        let start = first + span.start;
                        let predicate = batch.predicate_at(start);
                        if predicate.is_some_and(Function::is_f) {
                            rows = rest;
                            continue;
                        }
                        frame.rest = rest;
                        frame.key = &batch.words[start..start + span.len()];
                        frame.predicate = predicate;
                        rows = group;
                        level += 1;
                        continue;
                    }
                    frame.finish(roots, level)
                };
                if level == 0 {
                    break child;
                }
                level -= 1;
                let frame = &mut frames[level];
                rows = frame.rest;
                if child.is_empty() {
                    continue;
                }
                if let Some(f) = frame.predicate {
                    frame.push_branch(child.case(level, f));
                } else {
                    frame.keys.extend_from_slice(frame.key);
                    frame.children.push(child);
                }
            };
            // Finish cleanup that can call a backend before extend_root installs
            // the replacement and releases the old root.
            drop(frames);
            drop(batch);
            contribution
        });
    }

    /// Retains an independent reference to this relation's current snapshot.
    pub fn retain(&self, cx: &Context) -> Self {
        Self {
            root: self.root.retain(cx),
            args: self.args.clone(),
            endpoints: self.endpoints.clone(),
        }
    }

    /// Releases this relation's reference to its stored root.
    ///
    /// ```compile_fail,E0382
    /// use sra::{context::Context, rel::Rel};
    ///
    /// fn use_after_release(cx: &Context, rel: Rel) {
    ///     rel.release(cx);
    ///     let _ = rel.count(cx);
    /// }
    /// ```
    ///
    /// # Panics
    ///
    /// Panics if `cx` is another context. The relation is consumed, and its
    /// root stays retained until the owning context is dropped.
    pub fn release(self, cx: &Context) {
        self.root.release(cx);
    }
}
