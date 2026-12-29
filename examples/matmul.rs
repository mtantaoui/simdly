//! Matrix products of row-major `f32` and `f64` matrices with `SliceMatMul`,
//! and of transposed and scaled ones with `simdly::matrix`.
//!
//! ```sh
//! cargo run --example matmul
//! ```

use simdly::SliceMatMul;
use simdly::matrix::{MatMut, MatRef, gemm, syrk_lower};

fn main() {
    println!("backend: {}\n", simdly::backend());

    // A is 2 × 3, B is 3 × 2: element (i, j) of an r × c matrix is at i·c + j.
    let a = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let b = [7.0_f32, 8.0, 9.0, 10.0, 11.0, 12.0];
    let c = a.matmul(&b, 2, 3, 2);
    println!("A · B        = {c:?}"); // [58, 64, 139, 154]

    // Into an existing buffer: overwritten, or added to.
    let mut out = [f32::NAN; 4];
    a.matmul_into(&b, &mut out, 2, 3, 2);
    println!("out = A · B  = {out:?}");
    a.matmul_add_into(&b, &mut out, 2, 3, 2);
    println!("out += A · B = {out:?}");

    // A matrix–vector product is an n = 1 product.
    let m = [2.0_f64, 0.0, 0.0, 3.0];
    let v = [1.0_f64, 1.0];
    println!("M · v        = {:?}", m.matmul(&v, 2, 2, 1)); // [2, 3]

    // C = α · Aᵀ · B + β · C, on views: nothing is copied to transpose.
    let a = MatRef::row_major(&a, 2, 3);
    let mut c = [100.0_f32; 9];
    gemm(2.0, a.t(), a, 1.0, MatMut::row_major(&mut c, 3, 3));
    println!("C + 2·Aᵀ·A   = {c:?}");

    // The same product is symmetric: its lower triangle is enough.
    let mut c = [100.0_f32; 9];
    syrk_lower(2.0, a, 1.0, MatMut::row_major(&mut c, 3, 3));
    println!("lower only   = {c:?}");
}
