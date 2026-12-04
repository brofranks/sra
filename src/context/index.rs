//! Context-owned native indexes over ordered scalar positions.
//!
//! An index can share storage across roots with the same physical layout.
//! Each position remains independent even when several positions use the
//! same function manager. Logical declarations and rows live above this layer.

use std::sync::Arc;

use super::{Context, ManagerId};
use crate::backend::{BoolOp, Function};
use crate::index_store::{Id, Store};
use crate::util::count::Count;

// Amortize the fixed cost of collecting transient results.
const NODE_CAPACITY: usize = 65_536;
const EDGE_CAPACITY: usize = 262_144;

/// The identity of an ordered physical layout in its context.
///
/// A context interns one store for each exact sequence of function manager IDs.
/// Operations taking a context reject a foreign identity, including for
/// constant roots.
///
/// Run index operations outside scalar-store guards. Membership and Boolean
/// operations may call backends under index admission. Maintenance calls
/// [`FunctionManager::dec_refs`](crate::backend::FunctionManager::dec_refs)
/// exclusively. A backend under either guard must avoid reentering this index,
/// including through root retention or release. Nested calls to different
/// indexes must follow a consistent lock order across threads.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Index {
    owner: u64,
    position: usize,
}

impl Index {
    /// The index over the specified function managers, in physical level order.
    ///
    /// # Panics
    ///
    /// Panics if a manager belongs to another context or the layout has
    /// more levels than the native index can name.
    pub fn new(cx: &Context, mgrs: &[ManagerId]) -> Self {
        Self::with_capacity(cx, mgrs, NODE_CAPACITY, EDGE_CAPACITY)
    }

    /// The index over the given function managers with an initial arena capacity.
    ///
    /// The first request to register the layout sets its initial capacities.
    /// Subsequent requests for the layout use the same index.
    ///
    /// # Panics
    ///
    /// Panics if a manager is foreign, fewer than two nodes are reserved,
    /// or the layout or a capacity exceeds the native index range. For a new
    /// index, panics if the arena or unique-table sizes exceed the target's
    /// addressable capacity.
    pub fn with_capacity(cx: &Context, mgrs: &[ManagerId], nodes: usize, edges: usize) -> Self {
        assert!(
            mgrs.iter().all(|id| id.context == cx.sorts().id()),
            "manager belongs to another context"
        );
        assert!(mgrs.len() <= u32::MAX as usize, "too many index levels");
        assert!(
            (2..=u32::MAX as usize).contains(&nodes),
            "index node capacity must fit its terminals and node IDs"
        );
        assert!(edges <= u32::MAX as usize, "index edge capacity overflow");
        let registry = &cx.indexes;
        let lock = || registry.lock().expect("index registry must be usable");
        let find = |indexes: &[Arc<Store>]| {
            indexes.iter().position(|store| {
                store
                    .layout()
                    .iter()
                    .copied()
                    .eq(mgrs.iter().map(|id| id.index))
            })
        };
        let existing = find(&lock());
        let position = existing.unwrap_or_else(|| {
            let layout = mgrs.iter().map(|id| id.index).collect();
            // Arena construction can panic on the target's capacity limits.
            let candidate = Arc::new(Store::new(layout, nodes, edges));
            let mut indexes = lock();
            if let Some(position) = find(&indexes) {
                // The unregistered store contains only terminals and owns no partitions.
                return position;
            }
            indexes.push(candidate);
            indexes.len() - 1
        });
        Self {
            position,
            owner: cx.sorts().id(),
        }
    }

    /// Checks that this layout belongs to the supplied context.
    ///
    /// # Panics
    ///
    /// Panics if `cx` is another context.
    fn check(self, cx: &Context) {
        assert_eq!(
            self.owner,
            cx.sorts().id(),
            "index belongs to another context"
        );
    }

    fn store(self, cx: &Context) -> Arc<Store> {
        self.check(cx);
        cx.indexes.lock().expect("index registry must be usable")[self.position].clone()
    }

    /// The number of scalar positions in the physical layout.
    pub fn arity(self, cx: &Context) -> usize {
        self.store(cx).layout().len()
    }

    fn binding(self, index: usize) -> ManagerId {
        ManagerId {
            context: self.owner,
            index,
        }
    }

    /// The function manager ID for this level in the supplied context.
    ///
    /// # Panics
    ///
    /// Panics if `cx` is another context or `level` is outside the layout.
    pub fn manager(self, cx: &Context, level: usize) -> ManagerId {
        self.binding(self.store(cx).layout()[level])
    }

    /// The empty tuple set over this layout.
    pub fn empty(self, cx: &Context) -> IndexRoot {
        self.check(cx);
        self.adopt(Id::FALSE)
    }

    /// The complete tuple universe over this layout.
    pub fn full(self, cx: &Context) -> IndexRoot {
        self.check(cx);
        self.adopt(Id::TRUE)
    }

    fn adopt(self, id: Id) -> IndexRoot {
        IndexRoot { index: self, id }
    }

    fn id(self, root: &IndexRoot) -> Id {
        assert!(
            self == root.index,
            "index roots must share a physical layout"
        );
        root.id
    }

    /// Builds a level from scalar predicates and their continuations.
    ///
    /// Values outside the explicit cases follow `default`. Overlapping
    /// explicit cases must select the same native root, including cases
    /// that select `default`. A level with one reachable continuation
    /// collapses to that child.
    ///
    /// Each token must name a Boolean predicate in its indicated binding and
    /// stay referenced throughout this call. Copying a token retains nothing.
    ///
    /// # Panics
    ///
    /// Panics if the level is outside the layout, a root belongs to another
    /// index, a binding differs from the level, overlapping cases select
    /// different roots, or a retained child starts at or before this level.
    pub fn cases(
        self,
        cx: &Context,
        level: usize,
        default: &IndexRoot,
        cases: &[((ManagerId, Function), &IndexRoot)],
    ) -> IndexRoot {
        let store = self.store(cx);
        let mgr = self.binding(store.layout()[level]);
        let default = self.id(default);
        let cases = cases.iter().map(|&((id, p), child)| {
            assert!(id == mgr, "case must use the level's manager");
            (p, self.id(child))
        });
        let id = store.cases(&cx.managers, level, default, cases);
        self.adopt(id)
    }

    /// Builds a level from distinct keys in increasing numeric order.
    ///
    /// Keys use the packed encoding of
    /// [`FunctionManager::set`](crate::backend::FunctionManager::set). Each value
    /// has a nonempty continuation. Values outside the keys follow the empty
    /// continuation.
    ///
    /// # Panics
    ///
    /// Panics if the level is outside the layout, keys are malformed or
    /// disagree with the child count, a child is empty or belongs to another
    /// index, or a retained child starts at or before this level.
    pub fn values(
        self,
        cx: &Context,
        level: usize,
        keys: &[u64],
        children: &[IndexRoot],
    ) -> IndexRoot {
        let id = self.store(cx).values(
            &cx.managers,
            level,
            keys,
            children.iter().map(|child| self.id(child)),
        );
        self.adopt(id)
    }
}

/// One independently retained reference to a native tuple set.
///
/// Retain a root to create another owner. Release each owner explicitly.
/// Discarding a handle keeps its node reachable until the context drops.
/// The index traces the node's continuations while it is retained.
/// Use and release roots outside scalar-store guards. See [`Index`].
#[must_use = "release the native root in its context"]
#[derive(Debug)]
pub struct IndexRoot {
    index: Index,
    id: Id,
}

impl IndexRoot {
    /// The physical index interpreting this root.
    #[inline(always)]
    pub fn index(&self) -> Index {
        self.index
    }

    /// Whether this root represents the empty tuple set.
    #[inline(always)]
    pub fn is_empty(&self, cx: &Context) -> bool {
        self.index.check(cx);
        self.id == Id::FALSE
    }

    /// Whether one packed value per level forms a member of the root.
    ///
    /// # Panics
    ///
    /// Panics if the tuple has the wrong word count or a value is outside its
    /// level's sort, including at levels skipped by the root.
    pub fn contains(&self, cx: &Context, words: &[u64]) -> bool {
        self.index.store(cx).contains(&cx.managers, self.id, words)
    }

    /// The exact number of tuples, including all choices at skipped levels.
    pub fn count(&self, cx: &Context) -> Count {
        self.index.store(cx).count(&cx.managers, self.id)
    }

    /// The native Boolean combination of two tuple sets in the same index.
    ///
    /// # Panics
    ///
    /// Panics if the other root belongs to another index.
    pub fn apply(&self, cx: &Context, op: BoolOp, other: &Self) -> Self {
        let id = self
            .index
            .store(cx)
            .apply(&cx.managers, op, self.id, self.index.id(other));
        self.index.adopt(id)
    }

    /// The complement of this root over its complete tuple universe.
    pub fn not(&self, cx: &Context) -> Self {
        let id = self
            .index
            .store(cx)
            .apply(&cx.managers, BoolOp::AndNot, Id::TRUE, self.id);
        self.index.adopt(id)
    }

    /// Acquires an independent reference to this tuple set.
    pub fn retain(&self, cx: &Context) -> Self {
        if self.id.is_constant() {
            self.index.check(cx);
        } else {
            self.index.store(cx).inc_ref(&cx.managers, self.id);
        }
        self.index.adopt(self.id)
    }

    /// Releases this reference in its owning context.
    ///
    /// # Panics
    ///
    /// Panics if `cx` is another context. The handle is consumed, and its
    /// root stays retained until the owning context is dropped.
    pub fn release(self, cx: &Context) {
        if self.id.is_constant() {
            self.index.check(cx);
        } else {
            self.index.store(cx).dec_ref(&cx.managers, self.id);
        }
    }
}

/// Construction with one resolved store for all intermediate roots.
pub(super) mod build {
    use std::mem;

    use super::{BoolOp, Context, Function, Id, IndexRoot, ManagerId, Store};

    /// One temporary root in a builder's resolved store.
    ///
    /// Operations combine children from the same build.
    pub struct Root<'a> {
        store: &'a Store,
        cx: &'a Context,
        id: Id,
    }

    impl Root<'_> {
        fn own(&self, id: Id) -> Self {
            Self { id, ..*self }
        }

        pub fn empty(&self) -> Self {
            self.own(Id::FALSE)
        }

        pub fn full(&self) -> Self {
            self.own(Id::TRUE)
        }

        pub fn is_empty(&self) -> bool {
            self.id == Id::FALSE
        }

        pub fn values(&self, level: usize, keys: &[u64], children: &[Self]) -> Self {
            self.own(self.store.values(
                &self.cx.managers,
                level,
                keys,
                children.iter().map(|child| child.id),
            ))
        }

        pub fn case(&self, level: usize, predicate: Function) -> Self {
            self.own(self.store.cases(
                &self.cx.managers,
                level,
                Id::FALSE,
                [(predicate, self.id)].into_iter(),
            ))
        }

        pub fn union(&self, other: &Self) -> Self {
            self.own(
                self.store
                    .apply(&self.cx.managers, BoolOp::Or, self.id, other.id),
            )
        }
    }

    impl Drop for Root<'_> {
        fn drop(&mut self) {
            self.store.dec_ref(&self.cx.managers, self.id);
        }
    }

    /// Adds a contribution built from the empty root in this index.
    pub fn extend_root(
        cx: &Context,
        root: &mut IndexRoot,
        build: impl for<'a> FnOnce(&Root<'a>) -> Root<'a>,
    ) {
        let store = root.index.store(cx);
        let empty = Root {
            store: &store,
            cx,
            id: Id::FALSE,
        };
        let contribution = build(&empty);
        let mut next = empty.own(store.apply(&cx.managers, BoolOp::Or, root.id, contribution.id));
        // Finish fallible construction and cleanup before installing the new
        // root. Release the previous reference only after the replacement.
        drop(contribution);
        mem::swap(&mut root.id, &mut next.id);
    }

    /// Transfers a root after checking the declared physical columns.
    pub fn take_root(cx: &Context, root: &mut IndexRoot, columns: &[ManagerId]) -> IndexRoot {
        let index = root.index;
        let store = index.store(cx);
        assert!(
            store
                .layout()
                .iter()
                .map(|&position| index.binding(position))
                .eq(columns.iter().copied()),
            "native root must match the declared physical layout"
        );
        mem::replace(root, index.adopt(Id::FALSE))
    }
}
