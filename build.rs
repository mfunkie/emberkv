fn main() {
    println!("cargo:rerun-if-changed=src/backend.cpp");
    println!("cargo:rerun-if-changed=src/greedy.h");
    println!("cargo:rerun-if-changed=vendor/llama.cpp/include/llama.h");
    let dir = std::fs::canonicalize("vendor/build/bin").expect("Run ./build.sh first");
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .include("vendor/llama.cpp/include")
        .include("vendor/llama.cpp/ggml/include")
        .include("vendor/llama.cpp/common")
        .include("vendor/llama.cpp/vendor")
        .file("src/backend.cpp")
        .compile("backend");
    println!("cargo:rustc-link-search=native={}", dir.display());
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dir.display());
    for lib in ["llama-common", "llama", "ggml", "ggml-base"] {
        println!("cargo:rustc-link-lib={lib}");
    }
}
