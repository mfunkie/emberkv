#include <ggml.h>
#include <ggml-alloc.h>
#include <ggml-metal.h>
#include <random>
#include <cmath>
#include <vector>
#include <cstdio>
#include <cassert>
int main(){
    auto backend=ggml_backend_metal_init();
    assert(backend);
    std::mt19937 gen(0);
    std::normal_distribution<float> dist;
    for(int n:{256,2048,6656}){
        const int k=6656;
        auto ctx=ggml_init({4*1024*1024,nullptr,true});
        auto a=ggml_new_tensor_2d(ctx,GGML_TYPE_Q4_K,k,n);
        auto x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,k,8);
        auto buf=ggml_backend_alloc_ctx_tensors(ctx,backend);
        std::vector<float> data(k*n),v(k*8);
        for(auto &w:data)w=dist(gen)*0.01f;
        for(auto &w:v)w=dist(gen);
        std::vector<uint8_t> q(ggml_nbytes(a));
        ggml_quantize_chunk(GGML_TYPE_Q4_K,data.data(),q.data(),0,n,k,nullptr);
        ggml_get_type_traits(GGML_TYPE_Q4_K)->to_float(q.data(),data.data(),data.size());
        ggml_backend_tensor_set(a,q.data(),0,q.size());
        ggml_backend_tensor_set(x,v.data(),0,v.size()*sizeof(float));
        for(int m:{3,4,5,6,7,8}){
            auto tmp=ggml_init({4*1024*1024,nullptr,true});
            auto y=ggml_mul_mat(tmp,a,ggml_view_2d(tmp,x,k,m,x->nb[1],0));
            auto g=ggml_new_graph(tmp);
            ggml_build_forward_expand(g,y);
            auto dest=ggml_backend_alloc_ctx_tensors(tmp,backend);
            assert(ggml_backend_graph_compute(backend,g)==GGML_STATUS_SUCCESS);
            std::vector<float> out(n*m);
            ggml_backend_tensor_get(y,out.data(),0,out.size()*sizeof(float));
            double err=0,ref=0;
            for(int j=0;j<m;j++)for(int row=0;row<n;row+=7){
                double dot=0;
                for(int i=0;i<k;i++)dot+=double(data[row*k+i])*v[j*k+i];
                double delta=dot-out[j*n+row];
                err+=delta*delta;ref+=dot*dot;
            }
            double relative=sqrt(err/ref);
            printf("n=%d m=%d relative RMS %.8g\n",n,m,relative);
            assert(relative<0.001);
            ggml_backend_buffer_free(dest);ggml_free(tmp);
        }
        ggml_backend_buffer_free(buf);ggml_free(ctx);
    }
    ggml_backend_free(backend);
}
