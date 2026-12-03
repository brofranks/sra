//! Shared ownership of logical sorts, backends, function managers, and
//! predicates.
//!
//! A [`Context`] interns one bound manager per registered backend and scalar
//! sort and identifies it by a [`ManagerId`]. A [`Predicate`] retains the
//! context and its root in that manager. A field binding records the manager
//! selected for a scalar record member.

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex};

use crate::ast::{FuncDecl, Sorts};
use crate::backend::{Backend, BoolOp, Function, FunctionManager};
use crate::bdd::BddStore;
use crate::index_store::Store;
use crate::scalar::ScalarSort;
use crate::sparse::SparseStore;
use crate::util::count::Count;

pub mod index;

/// The ID of a function manager bound to one scalar sort within a context.
///
/// Equal IDs identify the same root namespace. Predicate operations require
/// all operands to belong to the same manager.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct ManagerId {
    context: u64,
    index: usize,
}

struct ContextData {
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

impl Drop for ContextData {
    fn drop(&mut self) {
        let indexes = self
            .indexes
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // Every index drops its store handle before its context. All operations
        // have finished, and the registry is the sole owner of each store.
        for store in indexes {
            Arc::get_mut(store)
                .expect("the registry must own the last store handle")
                .release(&self.managers);
        }
    }
}

/// One owned root reference to a predicate in a bound manager.
///
/// Cloning acquires a reference and dropping releases it. Both may enter the
/// backend store, so within a selector they are subject to the store access
/// rules of [`FunctionManager::refine`].
#[must_use = "predicate operations return a new predicate"]
#[derive(Debug)]
pub struct Predicate {
    cx: Context,
    manager: ManagerId,
    function: Function,
}

impl Predicate {
    /// The context retaining the predicate's storage.
    #[inline(always)]
    pub fn context(&self) -> &Context {
        &self.cx
    }

    /// The ID of the function manager interpreting this root.
    #[inline(always)]
    pub fn manager(&self) -> ManagerId {
        self.manager
    }

    /// The borrowed root token, without acquiring a reference.
    ///
    /// Keep this predicate live while borrowing the token. To keep the token
    /// after dropping the predicate, retain its context, acquire a reference
    /// with [`FunctionManager::inc_ref`], and release it with
    /// [`FunctionManager::dec_ref`] on the same manager before releasing the
    /// context.
    #[inline(always)]
    pub fn function(&self) -> Function {
        self.function
    }

    /// Whether `value` satisfies the predicate.
    ///
    /// # Panics
    ///
    /// Panics if `value` does not encode a value of the function manager's
    /// scalar sort.
    pub fn contains(&self, value: &[u64]) -> bool {
        self.cx.resolve(self.manager).evaluate(self.function, value) != 0
    }

    /// The exact number of accepted scalar values, without enumerating them.
    pub fn count(&self) -> Count {
        self.cx.resolve(self.manager).count(self.function)
    }

    #[inline(always)]
    fn check_manager(&self, other: &Self) {
        assert!(
            self.manager == other.manager,
            "operands must belong to the same manager"
        );
    }

    /// The Boolean combination of this predicate and `other`.
    ///
    /// # Panics
    ///
    /// Panics if `other` belongs to a different function manager.
    pub fn apply(&self, op: BoolOp, other: &Self) -> Self {
        self.check_manager(other);
        let f = self
            .cx
            .resolve(self.manager)
            .apply(op, self.function, other.function);
        self.cx.adopt(self.manager, f)
    }

    /// The intersection with `other`.
    ///
    /// # Panics
    ///
    /// Panics as [`Self::apply`] does.
    pub fn and(&self, other: &Self) -> Self {
        self.apply(BoolOp::And, other)
    }

    /// The union with `other`.
    ///
    /// # Panics
    ///
    /// Panics as [`Self::apply`] does.
    pub fn or(&self, other: &Self) -> Self {
        self.apply(BoolOp::Or, other)
    }

    /// The difference from `other`.
    ///
    /// # Panics
    ///
    /// Panics as [`Self::apply`] does.
    pub fn difference(&self, other: &Self) -> Self {
        self.apply(BoolOp::AndNot, other)
    }

    /// The complement within the function manager's scalar universe.
    pub fn not(&self) -> Self {
        let f = self
            .cx
            .resolve(self.manager)
            .apply(BoolOp::AndNot, Function::TRUE, self.function);
        self.cx.adopt(self.manager, f)
    }

    /// The predicate selecting `yes` where this predicate holds and `no`
    /// elsewhere.
    ///
    /// # Panics
    ///
    /// Panics if either operand belongs to a different function manager.
    pub fn ite(&self, yes: &Self, no: &Self) -> Self {
        self.check_manager(yes);
        self.check_manager(no);
        let f = self
            .cx
            .resolve(self.manager)
            .ite(self.function, yes.function, no.function);
        self.cx.adopt(self.manager, f)
    }
}

impl Clone for Predicate {
    fn clone(&self) -> Self {
        self.cx.resolve(self.manager).inc_ref(self.function);
        self.cx.adopt(self.manager, self.function)
    }
}

impl Drop for Predicate {
    fn drop(&mut self) {
        self.cx.resolve(self.manager).dec_ref(self.function);
    }
}

/// A shared owner of logical sorts, backends, bound managers, field bindings,
/// and native indexes.
///
/// Clones address the same storage and compare equal. Backend registration
/// and new bindings require exclusive access so manager resolution stays a
/// direct lookup during execution. Each live [`Predicate`], [`index::Index`],
/// and [`index::IndexRoot`] shares its context.
/// New bindings can be added whenever the context has a sole owner.
///
/// Dropping the final owner can enter scalar stores to release partitions
/// held by the index registry. Drop the final owner outside scalar-store
/// guards.
#[derive(Clone)]
pub struct Context {
    data: Arc<ContextData>,
}

impl Context {
    /// An empty context with a fresh identity.
    pub fn empty() -> Self {
        Self {
            data: Arc::new(ContextData {
                sorts: Sorts::default(),
                fields: HashMap::new(),
                indexes: Mutex::default(),
                managers: Vec::new(),
                bindings: Vec::new(),
                backends: Vec::new(),
            }),
        }
    }

    /// The logical declaration store shared by this context and its clones.
    pub fn sorts(&self) -> &Sorts {
        &self.data.sorts
    }

    fn data_mut(&mut self) -> &mut ContextData {
        Arc::get_mut(&mut self.data).expect("cannot change bindings on a shared context")
    }

    /// Registers `backend` under `name`.
    ///
    /// # Panics
    ///
    /// Panics if `name` is already registered or the context is shared.
    pub fn register_backend(&mut self, name: impl Into<Box<str>>, backend: impl Backend + 'static) {
        let name = name.into();
        let data = self.data_mut();
        assert!(
            data.backends.iter().all(|(n, _)| *n != name),
            "backend name {name:?} is already registered"
        );
        data.backends.push((name, Arc::new(backend)));
    }

    fn backend(&self, name: &str) -> usize {
        self.data
            .backends
            .iter()
            .position(|(n, _)| &**n == name)
            .unwrap_or_else(|| panic!("backend {name:?} is not registered"))
    }

    fn bound(&self, backend: usize, sort: ScalarSort) -> Option<ManagerId> {
        self.data
            .managers
            .iter()
            .zip(&self.data.bindings)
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
    /// Panics if the backend is unregistered, rejects `sort`, binds a
    /// different sort, or needs a new binding while the context is shared.
    pub fn bind(&mut self, name: &str, sort: ScalarSort) -> ManagerId {
        let backend = self.backend(name);
        if let Some(id) = self.bound(backend, sort) {
            return id;
        }
        let data = self.data_mut();
        let mgr = Arc::clone(&data.backends[backend].1)
            .bind(sort)
            .expect("backend must support the requested sort");
        assert!(mgr.sort() == sort, "backend bound a different scalar sort");
        let index = data.managers.len();
        data.managers.push(mgr);
        data.bindings.push(backend);
        ManagerId {
            context: data.sorts.id(),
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
        self.data.fields.get(&accessor).copied()
    }

    /// Binds a scalar record member to the named backend.
    ///
    /// Repeating the same selection returns the original function manager ID,
    /// including while the context is shared.
    ///
    /// # Panics
    ///
    /// Panics if the accessor is invalid as in [`Self::field`], the field is
    /// bound to another backend, the context is shared when binding a new
    /// field, or [`Self::bind`] rejects the backend or sort.
    pub fn bind_field(&mut self, accessor: FuncDecl, name: &str) -> ManagerId {
        let sort = self.field_sort(accessor);
        if let Some(&id) = self.data.fields.get(&accessor) {
            let backend = self.data.bindings[id.index];
            assert!(
                &*self.data.backends[backend].0 == name,
                "field is already bound to a different backend"
            );
            return id;
        }
        let id = self.bind(name, sort);
        self.data_mut().fields.insert(accessor, id);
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
            id.context == self.data.sorts.id(),
            "manager belongs to another context"
        );
        self.data.managers[id.index].as_ref()
    }

    /// The predicate adopting the owned reference to `function` in `mgr`.
    fn adopt(&self, mgr: ManagerId, function: Function) -> Predicate {
        Predicate {
            cx: self.clone(),
            manager: mgr,
            function,
        }
    }

    /// The empty predicate over `mgr`.
    ///
    /// # Panics
    ///
    /// Panics if `mgr` belongs to another context.
    pub fn f(&self, mgr: ManagerId) -> Predicate {
        self.resolve(mgr);
        self.adopt(mgr, Function::FALSE)
    }

    /// The full predicate over `mgr`.
    ///
    /// # Panics
    ///
    /// Panics if `mgr` belongs to another context.
    pub fn t(&self, mgr: ManagerId) -> Predicate {
        self.resolve(mgr);
        self.adopt(mgr, Function::TRUE)
    }

    /// The predicate denoting exactly the sorted, distinct `values` packed as
    /// in [`FunctionManager::set`].
    ///
    /// # Panics
    ///
    /// Panics if `mgr` belongs to another context or [`FunctionManager::set`]
    /// rejects `values`.
    pub fn set(&self, mgr: ManagerId, values: &[u64]) -> Predicate {
        self.adopt(mgr, self.resolve(mgr).set(values))
    }

    /// The predicate for the unsigned cut `x < bound` over `mgr`.
    ///
    /// # Panics
    ///
    /// Panics if `mgr` belongs to another context or [`FunctionManager::lt`]
    /// rejects the bound or sort.
    pub fn lt(&self, mgr: ManagerId, bound: &[u64]) -> Predicate {
        self.adopt(mgr, self.resolve(mgr).lt(bound))
    }

    /// The predicate `(x & mask) == value` over `mgr`.
    ///
    /// # Panics
    ///
    /// Panics if `mgr` belongs to another context or
    /// [`FunctionManager::masked_eq`] rejects the bit test.
    pub fn masked_eq(&self, mgr: ManagerId, mask: &[u64], value: &[u64]) -> Predicate {
        self.adopt(mgr, self.resolve(mgr).masked_eq(mask, value))
    }
}

impl fmt::Debug for Context {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Context")
            .field("id", &self.data.sorts.id())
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
        Arc::ptr_eq(&self.data, &other.data)
    }
}

impl Eq for Context {}
