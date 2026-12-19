// Narrow bridge to the pinned llama.cpp tensor backend. Rust owns the token loop.
#include <ggml-backend.h>
#include "common.h"
#include "speculative.h"
#include <stdexcept>
#include "greedy.h"
struct Backend {
    llama_model_ptr model, draft;
    llama_context_ptr ctx, dctx;
    const llama_vocab *vocab;
    std::unique_ptr<common_batch> batch;
    common_speculative *spec = nullptr;
    llama_tokens history, proposals;
    ~Backend() { if (spec) common_speculative_free(spec); }
    bool trim(int pos) {
        if (!llama_memory_seq_rm(llama_get_memory(ctx.get()),0,pos,-1)) return false;
        return !dctx || llama_memory_seq_rm(llama_get_memory(dctx.get()),0,pos,-1);
    }
};
extern "C" {
void gr_close(Backend *b) { delete b; llama_backend_free(); }
Backend *gr_open(const char *file, uint32_t context, uint32_t batch, int q4, int count, int outputs) try {
    ggml_backend_load_all();
    llama_backend_init();
    auto b=std::make_unique<Backend>();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=99;
    mp.vocab_only=context==0;
    b->model.reset(llama_model_load_from_file(file,mp));
    if (!b->model) return nullptr;
    b->vocab=llama_model_get_vocab(b->model.get());
    if (!context) return b.release();
    auto cp=llama_context_default_params();
    cp.swa_full=false;
    cp.n_ctx=context; cp.n_batch=batch; cp.n_ubatch=batch;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.n_outputs_max=cp.n_outputs_max_per_seq=outputs;
    if (q4) cp.type_k=cp.type_v=GGML_TYPE_Q4_1;
    b->ctx.reset(llama_init_from_model(b->model.get(),cp));
    if (!b->ctx) return nullptr;
    b->batch=std::make_unique<common_batch>(b->ctx.get());
    if (count) {
        const char *path=getenv("DRAFT_MODEL");
        b->draft.reset(llama_model_load_from_file(path?path:"weights/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",mp));
        if (!b->draft || llama_model_dflash_variant(b->draft.get())!=LLAMA_DFLASH_VARIANT_DFLASH2)
            throw std::runtime_error("Expected the Glimmer DFlash2 model");
        cp.ctx_other=b->ctx.get();
        cp.type_k=cp.type_v=GGML_TYPE_F16;
        cp.n_outputs_max=cp.n_outputs_max_per_seq=batch;
        b->dctx.reset(llama_init_from_model(b->draft.get(),cp));
        if (!b->dctx) return nullptr;
        common_params_speculative p;
        p.types={COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2};
        p.draft.n_max=count;
        p.draft.ctx_tgt=b->ctx.get(); p.draft.ctx_dft=b->dctx.get();
        b->spec=common_speculative_init(p,1);
        if (!b->spec) throw std::runtime_error("DFlash2 initialization failed");
    }
    return b.release();
} catch(const std::exception &e) {fprintf(stderr,"%s\n",e.what());return nullptr;}
int gr_tokens(Backend *b,const char *s,int len,int *out,int cap) {
    return llama_tokenize(b->vocab,s,len,out,cap,false,true);
}
int gr_piece(Backend *b,int tok,char *out,int cap) {
    return llama_token_to_piece(b->vocab,tok,out,cap,0,true);
}
void gr_clear(Backend *b) {
    llama_memory_clear(llama_get_memory(b->ctx.get()),false);
    if(b->dctx) llama_memory_clear(llama_get_memory(b->dctx.get()),false);
}
int gr_trim(Backend *b,int pos) {return b->trim(pos);}
int gr_rewind(Backend *b,int pos) {
    // All layers need the prefix that precedes the next query.
    for(auto *ctx : {b->ctx.get(),b->dctx.get()}) {
        if(!ctx) continue;
        auto oldest=llama_memory_seq_pos_min(llama_get_memory(ctx),0);
        auto window=llama_model_n_swa(llama_get_model(ctx));
        if (oldest>0 && (!window || oldest>std::max(0,pos-window))) return 0;
    }
    return b->trim(pos);
}
int gr_eval(Backend *b,const int *ids,int n,int pos,int all) try {
    auto &batch=*b->batch;
    batch.clear();
    for(int i=0;i<n;++i) batch.add(ids[i],pos+i,0,all||i==n-1);
    const int rc=llama_process(b->ctx.get(),LLAMA_PROCESS_TYPE_DECODE,batch.get());
    if (rc) return rc;
    if (b->spec && !common_speculative_process(b->spec,batch)) return -2;
    return 0;
} catch(const std::exception &e){fprintf(stderr,"%s\n",e.what());return -3;}
int gr_next(Backend *b,int index) {
    const float *logits=llama_get_logits_ith(b->ctx.get(),index);
    GGML_ASSERT(logits);
    return greedy_id(logits,llama_vocab_n_tokens(b->vocab));
}
int gr_stop(Backend *b,int tok) {return llama_vocab_is_eog(b->vocab,tok);}
int gr_draft(Backend *b,const int *tokens,int n,int last,int *out,int max,int first) try {
    // After begin, this single sequence only grows by the accepted block.
    if(first) b->history.assign(tokens,tokens+n);
    else b->history.insert(b->history.end(),tokens+b->history.size(),tokens+n);
    if(first) common_speculative_begin(b->spec,0,b->history);
    b->proposals.clear();
    auto &p=common_speculative_get_draft_params(b->spec,0);
    p={};p.drafting=true;p.n_max=max;p.pos0=n;p.id_last=last;
    p.prompt=&b->history;p.result=&b->proposals;
    common_speculative_draft(b->spec);
    if (!llama_memory_seq_rm(llama_get_memory(b->dctx.get()),0,n,-1)) return -1;
    int k=std::min(max,(int)b->proposals.size());
    std::copy_n(b->proposals.begin(),k,out);
    return k;
} catch(const std::exception &e){fprintf(stderr,"%s\n",e.what());return -1;}
void gr_accept(Backend *b,int n){common_speculative_accept(b->spec,0,n);}
}
extern "C" size_t gr_save(Backend *b,const char *file,const int *ids,size_t n) {
    return llama_state_seq_save_file(b->ctx.get(),file,0,ids,n);
}
extern "C" size_t gr_load(Backend *b,const char *file,int *ids,size_t cap) {
    size_t n=0;
    return llama_state_seq_load_file(b->ctx.get(),file,0,ids,cap,&n) ? n : 0;
}
extern "C" size_t gr_store_kv(Backend *b,int draft,const char *file,const int *ids,size_t n) {
    auto *ctx=draft ? b->dctx.get() : b->ctx.get();
    if (!ctx || llama_memory_seq_pos_max(llama_get_memory(ctx),0)!=(int)n-1) return 0;
    return llama_state_seq_save_file(ctx,file,0,ids,n);
}
extern "C" size_t gr_restore_kv(Backend *b,int draft,const char *file,int *ids,size_t cap) {
    auto *ctx=draft ? b->dctx.get() : b->ctx.get();
    size_t n=0;
    if(!ctx || !llama_state_seq_load_file(ctx,file,0,ids,cap,&n)) return 0;
    return llama_memory_seq_pos_max(llama_get_memory(ctx),0)==(int)n-1 ? n : 0;
}
