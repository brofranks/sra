//! Context ownership of logical sorts, backends, function managers, and
//! retained roots.
//!
//! A [`Context`] interns one bound manager per registered backend and scalar
//! sort and identifies it by a [`ManagerId`]. A field binding records the
//! manager selected for a scalar record member. These identities carry no
//! ownership. A stored [`Rel`](crate::rel::Rel) keeps a materialized root
//! in this arena.

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex};

use crate::ast::{FuncDecl, Sorts};
use crate::backend::{Backend, FunctionManager};
use crate::bdd::BddStore;
use crate::index_store::Store;
use crate::scalar::ScalarSort;
use crate::sparse::SparseStore;

pub mod index;
pub(super) use index::build::{Root, extend_root, take_root};

/// The ID of a function manager bound to one scalar sort within a context.
///
/// Equal IDs identify the same root namespace. The binding interprets each
/// native function token it produces.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct ManagerId {
    context: u64,
    index: usize,
}

/// A client-owned arena for declarations, function managers, and relation
/// storage.
///
/// Backend registration and field binding require exclusive access.
/// Operations and concurrent evaluations borrow the context. Dropping it
/// releases the partitions of nodes still stored, including nodes kept
/// reachable by discarded handles. Drop the context outside scalar-store
/// guards.
pub struct Context {
    sorts: Sorts,
    fields: HashMap<FuncDecl, ManagerId>,
    // Indexes release their partitions before function managers and backends drop.
    indexes: Mutex<Vec<Arc<Store>>>,
    // Bindings record the backend index in the same order as `managers`.
    bindings: Vec<usize>,
    // Fields drop in declaration order, keeping backends live while the
    // bound managers drop.
    managers: Vec<Box<dyn FunctionManager>>,
    backends: Vec<(Box<str>, Arc<dyn Backend>)>,
}

impl Context {
    /// An empty context with a fresh identity.
    pub fn empty() -> Self {
        Self {
            sorts: Sorts::default(),
            fields: HashMap::new(),
            indexes: Mutex::default(),
            managers: Vec::new(),
            bindings: Vec::new(),
            backends: Vec::new(),
        }
    }

    /// The logical declarations owned by this context.
    pub fn sorts(&self) -> &Sorts {
        &self.sorts
    }

    /// Registers `backend` under `name`.
    ///
    /// A resolved function manager borrows the registry through its last use.
    ///
    /// ```compile_fail,E0502
    /// use sra::{backend::Backend, context::{Context, ManagerId}};
    ///
    /// fn register(
    ///     cx: &mut Context, id: ManagerId, backend: impl Backend + 'static,
    /// ) {
    ///     let mgr = cx.resolve(id);
    ///     cx.register_backend("extra", backend);
    ///     let _ = mgr.sort();
    /// }
    /// ```
    ///
    /// # Panics
    ///
    /// Panics if `name` is already registered.
    pub fn register_backend(&mut self, name: impl Into<Box<str>>, backend: impl Backend + 'static) {
        let name = name.into();
        assert!(
            self.backends.iter().all(|(n, _)| *n != name),
            "backend name {name:?} is already registered"
        );
        self.backends.push((name, Arc::new(backend)));
    }

    fn backend(&self, name: &str) -> usize {
        self.backends
            .iter()
            .position(|(n, _)| &**n == name)
            .unwrap_or_else(|| panic!("backend {name:?} is not registered"))
    }

    fn bound(&self, backend: usize, sort: ScalarSort) -> Option<ManagerId> {
        self.managers
            .iter()
            .zip(&self.bindings)
            .position(|(a, &b)| b == backend && a.sort() == sort)
            .map(|index| ManagerId {
                context: self.sorts().id(),
                index,
            })
    }

    /// The named backend's function manager ID for `sort`, if bound.
    ///
    /// # Panics
    ///
    /// Panics if the backend is unregistered.
    pub fn manager(&self, name: &str, sort: ScalarSort) -> Option<ManagerId> {
        self.bound(self.backend(name), sort)
    }

    /// Binds the named backend to `sort` or returns its existing
    /// function manager ID.
    ///
    /// # Panics
    ///
    /// Panics if the backend is unregistered, rejects `sort`, or binds a
    /// different sort.
    pub fn bind(&mut self, name: &str, sort: ScalarSort) -> ManagerId {
        let backend = self.backend(name);
        if let Some(id) = self.bound(backend, sort) {
            return id;
        }
        let mgr = Arc::clone(&self.backends[backend].1)
            .bind(sort)
            .expect("backend must support the requested sort");
        assert!(mgr.sort() == sort, "backend bound a different scalar sort");
        let index = self.managers.len();
        self.managers.push(mgr);
        self.bindings.push(backend);
        ManagerId {
            context: self.sorts.id(),
            index,
        }
    }

    fn field_sort(&self, accessor: FuncDecl) -> ScalarSort {
        accessor
            .resolve(self.sorts())
            .field_sort()
            .expect("field must project a scalar record member")
    }

    /// The function manager ID for a scalar record member, if configured.
    ///
    /// # Panics
    ///
    /// Panics if `accessor` belongs to another context or does not project a
    /// scalar record member.
    pub fn field(&self, accessor: FuncDecl) -> Option<ManagerId> {
        self.field_sort(accessor);
        self.fields.get(&accessor).copied()
    }

    /// Binds a scalar record member to the named backend.
    ///
    /// Repeating the same selection returns the original function manager ID.
    ///
    /// # Panics
    ///
    /// Panics if the accessor is invalid as in [`Self::field`], the field is
    /// bound to another backend, or [`Self::bind`] rejects the backend or sort.
    pub fn bind_field(&mut self, accessor: FuncDecl, name: &str) -> ManagerId {
        let sort = self.field_sort(accessor);
        if let Some(&id) = self.fields.get(&accessor) {
            let backend = self.bindings[id.index];
            assert!(
                &*self.backends[backend].0 == name,
                "field is already bound to a different backend"
            );
            return id;
        }
        let id = self.bind(name, sort);
        self.fields.insert(accessor, id);
        id
    }

    /// The bound manager identified by `id`.
    ///
    /// # Panics
    ///
    /// Panics if `id` belongs to another context.
    #[inline(always)]
    pub fn resolve(&self, id: ManagerId) -> &dyn FunctionManager {
        assert!(
            id.context == self.sorts.id(),
            "manager belongs to another context"
        );
        self.managers[id.index].as_ref()
    }
}

impl fmt::Debug for Context {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Context")
            .field("id", &self.sorts.id())
            .finish_non_exhaustive()
    }
}

impl Default for Context {
    /// A context with default sparse and BDD stores registered as `sparse`
    /// and `bdd`.
    fn default() -> Self {
        let mut cx = Self::empty();
        cx.register_backend("sparse", SparseStore::default());
        cx.register_backend("bdd", BddStore::default());
        cx
    }
}

impl PartialEq for Context {
    fn eq(&self, other: &Self) -> bool {
        self.sorts.id() == other.sorts.id()
    }
}

impl Eq for Context {}

impl Drop for Context {
    fn drop(&mut self) {
        let indexes = self
            .indexes
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // Public handles contain only IDs. Operations borrow the context and
        // keep their store handles private, so only the registry still owns
        // each store. Even nodes with outstanding references release their
        // partitions here.
        for store in indexes {
            Arc::get_mut(store)
                .expect("the registry must own the last store handle")
                .release(&self.managers);
        }
    }
}
