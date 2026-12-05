use std::{env, path::Path, process::Command};

fn main() {
    // The prebuilt ONNX Runtime that `ort` downloads for macOS contains the
    // CoreML execution provider. Its static archive references
    // `___isPlatformVersionAtLeast`, which lives in clang's compiler-rt rather
    // than libSystem. Link compiler-rt explicitly so a release build succeeds
    // on Apple silicon. Linux builds skip this branch entirely.
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }

    let Ok(output) = Command::new("clang").arg("-print-resource-dir").output() else {
        println!("cargo:warning=could not locate clang resource dir; skipping compiler-rt link");
        return;
    };
    if !output.status.success() {
        println!("cargo:warning=clang -print-resource-dir failed; skipping compiler-rt link");
        return;
    }

    let resource_dir = String::from_utf8_lossy(&output.stdout).trim().to_string();
    let darwin_dir = Path::new(&resource_dir).join("lib").join("darwin");
    if !darwin_dir.join("libclang_rt.osx.a").is_file() {
        println!(
            "cargo:warning=libclang_rt.osx.a not found under {}; skipping compiler-rt link",
            darwin_dir.display()
        );
        return;
    }

    println!("cargo:rustc-link-search=native={}", darwin_dir.display());
    println!("cargo:rustc-link-lib=static=clang_rt.osx");
}
