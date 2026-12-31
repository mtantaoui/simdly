//! Element-wise `+ - * /` on `Vec<f32>` and `Vec<f64>` with `SliceExt`.
//!
//! ```sh
//! cargo run --example arithmetic
//! ```

use simdly::SliceExt;

fn main() {
    let a: Vec<f32> = (1..=10).map(|i| i as f32).collect();
    let b = vec![2.0_f32; 10];

    println!("backend: {}\n", simdly::backend());
    println!("a     = {a:?}");
    println!("b     = {b:?}\n");
    println!("a + b = {:?}", a.add(&b));
    println!("a - b = {:?}", a.sub(&b));
    println!("a * b = {:?}", a.mul(&b));
    println!("a / b = {:?}", a.div(&b));

    // One value on the right of every element.
    println!("\na - 1   = {:?}", a.sub_scalar(1.0));
    println!("a / 4   = {:?}", a.div_scalar(4.0));

    // In place: no allocation.
    let mut c = a.clone();
    c.mul_assign(&b);
    c.sub_assign(&a);
    c.add_scalar_assign(0.5);
    println!("\na * b - a + 0.5, in place = {c:?}");

    // Several operands at once, in place: y += 0.5·x, then y clamped to
    // bounds of its own for each element.
    let x = [2.0_f64, 4.0, 6.0];
    let mut y = [1.0_f64, 1.0, 1.0];
    y.axpy(0.5, &x);
    println!("\ny + 0.5·x = {y:?}");
    y.clamp_bounds_assign(&[0.0, 0.0, 5.0], &[1.5, f64::INFINITY, 9.0]);
    println!("clamped   = {y:?}");
    y.max_assign(&[4.0, 2.0, 1.0]);
    println!("max       = {y:?}");

    // Every product of an element of one slice and one of another: a 2 × 3
    // matrix, row by row.
    println!("\nouter     = {:?}", [1.0_f64, 10.0].outer(&x));

    // `f64` works the same way.
    let x = vec![0.1_f64, 0.2, 0.3];
    println!("\nf64: {x:?} + {x:?} = {:?}", x.add(&x));
}
