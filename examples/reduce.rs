//! Reductions of `f32` and `f64` slices with `SliceReduce`.
//!
//! ```sh
//! cargo run --example reduce
//! ```

use simdly::SliceReduce;

fn main() {
    println!("backend: {}\n", simdly::backend());

    let x = [3.0_f64, -4.0, 0.0, 1.0];
    let y = [1.0_f64, 2.0, 3.0, 4.0];
    println!("sum    = {}", x.sum()); // 0
    println!("asum   = {}", x.asum()); // 8, the L1 norm
    println!("dot    = {}", x.dot(&y)); // -1
    println!("nrm2   = {:.4}", x.nrm2()); // 5.0990, the L2 norm
    println!("amax   = {}", x.amax()); // 4, the L∞ norm
    println!("min    = {:?} at {:?}", x.min(), x.argmin()); // -4 at 1
    println!("max    = {:?} at {:?}", x.max(), x.argmax()); // 3 at 0

    // `min` and `max` ignore NaNs, `amax` does not.
    let z = [1.0_f32, f32::NAN, -2.0];
    println!("\nwith a NaN: min = {:?}, amax = {}", z.min(), z.amax());

    // Adding a million times 0.1: the error of a plain loop grows with the
    // length, `sum`'s hardly does.
    let tenths = vec![0.1_f32; 1_000_000];
    println!(
        "\n1 000 000 × 0.1: sum = {}, scalar loop = {}",
        tenths.sum(),
        tenths.iter().sum::<f32>()
    );
}
