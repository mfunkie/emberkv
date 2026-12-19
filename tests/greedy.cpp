#include "../src/greedy.h"
#include <algorithm>
#include <cassert>
#include <random>
#include <vector>
#include <cstdio>
int main(){
    std::mt19937 gen(42);
    for(int n: {1,3,15,16,17,31,128,202048}) {
        std::vector<float>x(n);
        for(int rep=0;rep<128;rep++){
            for(float&v:x) v=float(gen()%997)-500;
            if (rep%2) x[gen()%n]=NAN;
            if (rep%3==0) x[gen()%n]=INFINITY;
            if (rep%5==0) x[0]=NAN;
            if (rep%7==0) std::fill(x.begin(),x.end(),-INFINITY);
            int expected=0;
            for(int i=1;i<n;++i) if(x[i]>x[expected])expected=i;
            assert(expected==greedy_id(x.data(),n));
        }
    }
    puts("1,024 argmax checks passed");
}
