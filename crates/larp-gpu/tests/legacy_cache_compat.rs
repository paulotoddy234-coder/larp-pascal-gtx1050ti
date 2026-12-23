#[test]
fn legacy_cache_and_ambient_contract() {
    let shader = include_str!("../src/shader_cache.rs");
    let pipeline = include_str!("../src/pipeline/host.rs");
    assert!(shader.contains(r#"const MAGIC: &[u8; 4] = b"VSH5";"#));
    assert!(shader.contains(r#"const MESH_MAGIC: &[u8; 4] = b"VSH6";"#));
    assert!(shader.contains("BaseUnpromoted"));
    assert!(pipeline.contains("sun_tile_lean_compute_guard"));
    assert!(pipeline.contains("lean_keeps_replacement"));
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders/replace");
    for ext in ["cbvs", "srvs", "tsrvs", "tuavs"] {
        assert!(!root.join(format!("34fb51b8a0312e82.compute.{ext}")).exists());
        for name in ["2dc364df5d3278b8", "940c2635dc1312f4", "f0c91b4d2578f5bf"] {
            assert!(root.join(format!("{name}.compute.{ext}")).is_file());
        }
    }
}
