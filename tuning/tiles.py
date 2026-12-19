from pathlib import Path
root=Path("vendor/llama.cpp/ggml/src/ggml-metal")
p=root/"ggml-metal-device.cpp"
s=p.read_text()
s=s.replace("    res.nsg = ggml_metal_halve_to_limit(nsg, n_steps);",'''    const bool tune = type == GGML_TYPE_Q4_K && res.rt == 1 && op->src[1]->ne[1]>=3 && op->src[1]->ne[1]<=8;
    static const int groups = std::getenv("GLIMMER_NSG") ? std::atoi(std::getenv("GLIMMER_NSG")) : 0;
    static const int tiles = std::getenv("GLIMMER_NT") ? std::atoi(std::getenv("GLIMMER_NT")) : 0;
    if (tune && (groups==2 || groups==4 || groups==8 || groups==16)) nsg=groups;
    res.nsg = ggml_metal_halve_to_limit(nsg, n_steps);''')
s=s.replace("    res.nt = ggml_metal_halve_to_limit(GGML_METAL_MMA_NT_MAX, std::min(nt_smem, nt_rows));","    res.nt = ggml_metal_halve_to_limit(tune && (tiles==1 || tiles==2) ? tiles : GGML_METAL_MMA_NT_MAX, std::min(nt_smem, nt_rows));")
p.write_text(s)
p=root/"ggml-metal-common.cpp"
s=p.read_text().replace("    // the batch shape goes into int16 function constants",'''    static const bool alt = getenv("GLIMMER_MV_EXT") != nullptr;
    if (alt && src0->type == GGML_TYPE_Q4_K && src1->ne[1]>=4 && src1->ne[1]<=8) return false;
    // the batch shape goes into int16 function constants''')
p.write_text(s)
