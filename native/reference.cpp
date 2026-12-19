// Test oracle only. Nothing in the native executable links to this file.
#include "llama.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstring>
#include <vector>
#include <string>
static bool tap(ggml_tensor *t, bool ask, void *) {
    std::string name = t->name;
    if (name != "l_out-0" && name != "l_out-3" && name != "l_out-51") return false;
    if (ask) return true;
    if (t->type != GGML_TYPE_F32 || t->ne[0]!=6656 || !ggml_is_contiguous(t)) std::abort();
    std::vector<float> row(6656);
    ggml_backend_tensor_get(t, row.data(), ggml_nbytes(t) - row.size()*4, row.size()*4);
    FILE *fp=fopen(("target/reference-"+name).c_str(),"wb");
    if (!fp || fwrite(row.data(),4,row.size(),fp)!=row.size()) std::abort();
    fclose(fp);
    return true;
}
int main() {
    ggml_backend_load_all();
    llama_backend_init();
    auto mp=llama_model_default_params(); mp.n_gpu_layers=99;
    auto model=llama_model_load_from_file("weights/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",mp);
    if (!model) return 1;
    auto cp=llama_context_default_params();cp.n_ctx=8192;cp.cb_eval=tap;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    auto ctx=llama_init_from_model(model,cp);
    if(!ctx) return 2;
    std::vector<llama_token> ids;
    int id;
    while(scanf("%d",&id)==1) ids.push_back(id);
    if(ids.empty()||ids.size()>128) return 3;
    if(llama_decode(ctx,llama_batch_get_one(ids.data(),ids.size()))) return 4;
    auto p=llama_get_logits_ith(ctx,-1);
    int best=0;
    for(int i=1;i<202048;++i)if(p[i]>p[best])best=i;
    printf("%d\n",best);
    llama_free(ctx);llama_model_free(model);llama_backend_free();
}
