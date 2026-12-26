//! Element-wise math functions on `Vec<f32>` and `Vec<f64>` with `SliceMath`.
//!
//! ```sh
//! cargo run --example math
//! ```

use simdly::SliceMath;

fn main() {
    let x = vec![-2.5_f32, -1.0, -0.0, 0.0, 1.0, f32::NEG_INFINITY, f32::NAN];

    println!("backend: {}\n", simdly::backend());
    println!("x      = {x:?}");
    println!("|x|    = {:?}", x.abs());
    println!("√x     = {:?}", x.sqrt());
    println!("∛x     = {:?}", x.cbrt());
    println!("⌈x⌉    = {:?}", x.ceil());
    println!("⌊x⌋    = {:?}", x.floor());
    println!("trunc  = {:?}", x.trunc());
    println!("round  = {:?}", x.round());
    println!("rte    = {:?}", x.round_ties_even());
    println!("1/x    = {:?}", x.recip());
    println!("sign   = {:?}", x.sign());
    println!("clamp  = {:?}", x.clamp(-1.5, 0.5));
    println!("x % 0.75 = {:?}", x.fmod_scalar(0.75));
    println!("rem 0.75 = {:?}", x.remainder_scalar(0.75));
    println!("eˣ     = {:?}", x.exp());
    println!("erf x  = {:?}", x.erf());
    println!("gelu x = {:?}", x.gelu());
    println!("x^2.5  = {:?}", x.powf_scalar(2.5));
    println!("x^3    = {:?}", x.powi(3));
    println!("ln x   = {:?}", x.ln());
    println!("ln(1+x) = {:?}", x.log1p());
    println!("σ(x)   = {:?}", x.sigmoid());
    println!("ln σ(x) = {:?}", x.log_sigmoid());
    println!("ln(1+eˣ) = {:?}", x.softplus());
    println!("sinh x = {:?}", x.sinh());
    println!("cosh x = {:?}", x.cosh());
    println!("tanh x = {:?}", x.tanh());
    println!("atanh x = {:?}", x.atanh());
    println!("asinh x = {:?}", x.asinh());
    println!("acosh x = {:?}", x.acosh());
    println!("sin x  = {:?}", x.sin());
    // Both at once, faster than `sin` then `cos`, without allocating.
    let (mut sin, mut cos) = (x.clone(), x.clone());
    x.sin_cos_into(&mut sin, &mut cos);
    println!("sin x  = {sin:?}, cos x = {cos:?}");
    println!("cos x  = {:?}", x.cos());
    println!("tan x  = {:?}", x.tan());
    println!("acos x = {:?}", x.acos());
    println!("asin x = {:?}", x.asin());
    println!("atan x = {:?}", x.atan());
    let ones = vec![-1.0_f32; x.len()];
    println!("atan2(x, -1) = {:?}", x.atan2(&ones));
    println!("hypot(x, -1) = {:?}", x.hypot(&ones));
    println!("hypot3(x, -1, -1) = {:?}", x.hypot3(&ones, &ones));
    println!(
        "hypot4(x, -1, -1, -1) = {:?}",
        x.hypot4(&ones, &ones, &ones)
    );

    // In place, and on `f64`.
    let mut y = vec![-0.1_f64, 0.2, -0.3];
    y.abs_in_place();
    println!("\n|y|    = {y:?}");
    y.sqrt_in_place();
    println!("√|y|   = {y:?}");
}
