//! Matrix products of row-major `f32` and `f64` matrices with `SliceMatMul`.
//!
//! ```sh
//! cargo run --example matmul
//! ```

use simdly::SliceMatMul;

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
}
