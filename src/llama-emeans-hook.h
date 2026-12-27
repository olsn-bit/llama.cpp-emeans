#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include <cstdlib>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

struct llama_emeans_api {
    using register_native_fn      = bool (*)(const char *, int, const void *, int64_t, int64_t, int64_t, const void *, const void *, int64_t, bool);
    using get_emeans_host_buft_fn = ggml_backend_buffer_type_t (*)(void);

    register_native_fn      register_native      = nullptr;
    get_emeans_host_buft_fn get_emeans_host_buft = nullptr;
    bool resolved = false;

    static llama_emeans_api & get() {
        static llama_emeans_api api;
        if (!api.resolved) {
            HMODULE mod = GetModuleHandleA("ggml-hip.dll");
            if (!mod) mod = GetModuleHandleA("ggml-cuda.dll");
            if (!mod) mod = GetModuleHandleA(nullptr);
            if (mod) {
                api.register_native      = reinterpret_cast<register_native_fn>(GetProcAddress(mod, "ggml_cuda_emeans_register_native"));
                api.get_emeans_host_buft = reinterpret_cast<get_emeans_host_buft_fn>(GetProcAddress(mod, "ggml_backend_cuda_emeans_host_buffer_type"));
            }
            api.resolved = (api.register_native != nullptr);
        }
        return api;
    }

    bool ok_native() const { return register_native != nullptr; }
};
#else
#include <dlfcn.h>

struct llama_emeans_api {
    using register_native_fn      = bool (*)(const char *, int, const void *, int64_t, int64_t, int64_t, const void *, const void *, int64_t, bool);
    using get_emeans_host_buft_fn = ggml_backend_buffer_type_t (*)(void);

    register_native_fn      register_native      = nullptr;
    get_emeans_host_buft_fn get_emeans_host_buft = nullptr;
    bool resolved = false;

    static llama_emeans_api & get() {
        static llama_emeans_api api;
        if (!api.resolved) {
            void * mod = dlopen("libggml-cuda.so", RTLD_LAZY | RTLD_NOLOAD);
            if (!mod) mod = dlopen("libggml-hip.so", RTLD_LAZY | RTLD_NOLOAD);
            void * handle = mod ? mod : RTLD_DEFAULT;
            api.register_native      = reinterpret_cast<register_native_fn>(dlsym(handle, "ggml_cuda_emeans_register_native"));
            api.get_emeans_host_buft = reinterpret_cast<get_emeans_host_buft_fn>(dlsym(handle, "ggml_backend_cuda_emeans_host_buffer_type"));
            api.resolved = (api.register_native != nullptr);
        }
        return api;
    }

    bool ok_native() const { return register_native != nullptr; }
};
#endif
