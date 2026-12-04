//! Public contracts for context binding and function manager resolution.
//!
//! Small stores exercise backend selection, sort compatibility, and the
//! identity of each binding.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use sra::backend::{Backend, FunctionManager};
use sra::bdd::BddStore;
use sra::context::Context;
use sra::scalar::ScalarSort;
use sra::sparse::SparseStore;

const BACKENDS: [&str; 2] = ["bdd", "sparse"];
const BV1: ScalarSort = ScalarSort::bv(1);
const BV4: ScalarSort = ScalarSort::bv(4);

/// A backend that rejects every sort.
struct Nothing;

impl Backend for Nothing {
    fn bind(self: Arc<Self>, _: ScalarSort) -> Option<Box<dyn FunctionManager>> {
        None
    }
}

/// A backend that always binds a function manager for the Boolean sort.
struct Boolean;

impl Backend for Boolean {
    fn bind(self: Arc<Self>, _: ScalarSort) -> Option<Box<dyn FunctionManager>> {
        Arc::new(BddStore::with_capacity(2, 0, 1)).bind(ScalarSort::bool())
    }
}

fn tiny() -> Context {
    let mut cx = Context::empty();
    cx.register_backend("bdd", BddStore::with_capacity(2, 0, 1));
    cx.register_backend("sparse", SparseStore::with_capacity(2, 0, 1));
    cx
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

// --- registration and binding ----

#[test]
fn the_default_context_provides_both_backends() {
    let mut cx = Context::default();
    for sort in [
        BV4,
        ScalarSort::bool(),
        BV1,
        ScalarSort::bv(70),
        ScalarSort::symbol(),
    ] {
        let ids = BACKENDS.map(|name| cx.bind(name, sort));
        assert_ne!(ids[0], ids[1]);
        for id in ids {
            assert_eq!(cx.resolve(id).sort(), sort);
        }
    }
    // Only the decision-diagram backend constructs masked bit predicates.
    let ids = BACKENDS.map(|name| cx.bind(name, BV4));
    let [bdd, sparse] = ids.map(|id| cx.resolve(id));
    bdd.dec_ref(bdd.masked_eq(&[3], &[1]));
    rejects("cannot construct masked bit predicates", || {
        sparse.dec_ref(sparse.masked_eq(&[3], &[1]));
    });
}

#[test]
#[should_panic(expected = "backend name \"bdd\" is already registered")]
fn a_duplicate_backend_name_is_rejected() {
    tiny().register_backend("bdd", Nothing);
}

#[test]
#[should_panic(expected = "backend \"sat\" is not registered")]
fn an_unknown_backend_name_is_rejected() {
    tiny().bind("sat", BV4);
}

#[test]
fn existing_manager_bindings_survive_additional_bindings() {
    let mut cx = tiny();
    let ids = BACKENDS.map(|name| cx.bind(name, BV4));
    assert_ne!(ids[0], ids[1]);
    assert_ne!(cx.bind("bdd", ScalarSort::bv(12)), ids[0]);
    for (name, id) in BACKENDS.into_iter().zip(ids) {
        assert_eq!(cx.bind(name, BV4), id);
    }
    let sort = ScalarSort::bv(13);
    let id = cx.bind("bdd", sort);
    assert_eq!(cx.resolve(id).sort(), sort);
}

#[test]
#[should_panic(expected = "backend must support the requested sort")]
fn an_unsupported_sort_is_rejected() {
    let mut cx = Context::empty();
    cx.register_backend("nothing", Nothing);
    cx.bind("nothing", BV4);
}

#[test]
#[should_panic(expected = "backend bound a different scalar sort")]
fn a_binding_reporting_the_wrong_sort_is_rejected() {
    let mut cx = Context::empty();
    cx.register_backend("boolean", Boolean);
    cx.bind("boolean", BV1);
}

// --- field binding ----

#[test]
fn selections_belong_to_individual_record_members() {
    let mut cx = tiny();
    let sorts = cx.sorts();
    let members = [("x", sorts.bv(4)), ("x", sorts.bv(4))];
    let pair = sorts.record("Pair", &members);
    let a = sorts.project(pair, 0);
    let b = sorts.project(pair, 1);
    let other = sorts.project(sorts.record("Other", &members), 0);
    assert_eq!(cx.manager("bdd", BV4), None);
    assert_eq!(cx.field(a), None);
    let bdd = cx.bind_field(a, "bdd");
    assert_eq!(cx.manager("bdd", BV4), Some(bdd));
    assert_eq!(cx.field(b), None);
    assert_eq!(cx.field(other), None);
    rejects("already bound to a different backend", || {
        cx.bind_field(a, "sparse");
    });
    assert_eq!(cx.manager("sparse", BV4), None);
    let sparse = cx.bind_field(b, "sparse");
    assert_ne!(bdd, sparse);
    assert_eq!(cx.bind_field(other, "bdd"), bdd);

    let again = cx.sorts().record("Pair", &members);
    assert_eq!(cx.bind_field(cx.sorts().project(again, 0), "bdd"), bdd);
    assert_eq!(cx.field(b), Some(sparse));
}

#[test]
fn fields_require_local_scalar_record_projections() {
    let mut cx = tiny();
    let sorts = cx.sorts();
    let a = sorts.bool();
    let r = sorts.record("R", &[("a", a)]);
    let nested = sorts.record("Nested", &[("r", r)]);
    for decl in [
        sorts.constructor(r),
        sorts.project(nested, 0),
        sorts.project(sorts.product([a, a]), 0),
    ] {
        let reason = "field must project a scalar record member";
        rejects(reason, || {
            cx.field(decl);
        });
        rejects(reason, || {
            cx.bind_field(decl, "sparse");
        });
    }

    let other = Context::empty();
    let sorts = other.sorts();
    let decl = sorts.project(sorts.record("R", &[("a", sorts.bool())]), 0);
    let reason = "declaration belongs to another store";
    rejects(reason, || {
        cx.field(decl);
    });
    rejects(reason, || {
        cx.bind_field(decl, "bdd");
    });
}
